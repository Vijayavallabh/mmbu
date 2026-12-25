"""Vocabulary trimming (train/trim_vocab.py) on a tiny synthetic byte-level BPE tokenizer and a toy tied-embedding model.

The pure-Python BPE reference runs everywhere; the cross-checks against the `tokenizers` library run where it is
installed (Env A: `uv run --project envs/train --no-sync pytest tests/test_trim_vocab.py`).
"""
from __future__ import annotations

import json
import random
import struct
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

from package.safetensors_io import iter_tensors, read_header
from train import trim_vocab as T

ADDED = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>",
         "<think>", "</think>"]
EXTRA_DECODER_ONLY = ["<|audio_pad|>"]            # like Qwen3.5: in tokenizer_config.json only
PAD_ROWS = 5                                      # embedding rows past the tokenizer (vocab padding)
HIDDEN = 4

WORDS = {"cyst": 9, "cystic": 5, "lesion": 8, "normal": 7, "benign": 6, "malignant": 4, "answer": 6, "rationale": 4,
         "αβγ": 5, "μm": 4, "中文": 6, "中国": 5, "привет": 4, "naïve": 3, "≤5": 3, "中≤": 2}
TEMPLATE = ("{%- for m in messages %}{{- '<|im_start|>' + m.role + '\\n' }}{%- if m.content is string %}{{- m.content }}"
            "{%- else %}{%- for c in m.content %}{%- if c.type == 'image' %}{{- '<|vision_start|><|image_pad|><|vision_end|>' }}"
            "{%- else %}{{- c.text }}{%- endif %}{%- endfor %}{%- endif %}{{- '<|im_end|>\\n' }}{%- endfor %}"
            "{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n' }}{%- endif %}")


# ---------------------------------------------------------------------------------------------- synthetic tokenizer
def _pretokenize(text: str) -> list[str]:
    """Simplified GPT-2 style pre-tokenizer for the reference encoder: words keep their leading space."""
    out, cur = [], ""
    for ch in text:
        if ch == " " and cur:
            out.append(cur)
            cur = ""
        cur += ch
    if cur:
        out.append(cur)
    return [T.bytes_token(w.encode("utf-8")) for w in out]


def _train_bpe(words: dict[str, int], n_merges: int) -> list[tuple[str, str]]:
    seqs = {tuple(T.bytes_token(w.encode())): f for w, f in words.items()}
    seqs.update({tuple(T.bytes_token((" " + w).encode())): f for w, f in words.items()})
    merges = []
    for _ in range(n_merges):
        pairs = Counter()
        for s, f in seqs.items():
            for a, b in zip(s, s[1:]):
                pairs[(a, b)] += f
        if not pairs:
            break
        (a, b), _ = max(pairs.items(), key=lambda kv: (kv[1], kv[0]))
        merges.append((a, b))
        new = {}
        for s, f in seqs.items():
            out, i = [], 0
            while i < len(s):
                if i + 1 < len(s) and s[i] == a and s[i + 1] == b:
                    out.append(a + b)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            new[tuple(out)] = new.get(tuple(out), 0) + f
        seqs = new
    return merges


def _tokenizer_json(merges) -> dict:
    vocab = {T.BYTE_ENCODER[b]: i for i, b in enumerate(sorted(T.BYTE_ENCODER))}
    for a, b in merges:
        vocab.setdefault(a + b, len(vocab))
    n = len(vocab)
    added = [{"id": n + k, "content": c, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": not c.startswith("<think") and not c.startswith("</think")} for k, c in enumerate(ADDED)]
    return {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
            "normalizer": {"type": "NFC"},
            "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": True},
            "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
            "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                      "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": False,
                      "vocab": vocab, "merges": [f"{a} {b}" for a, b in merges]}}


def _write_st(path: Path, tensors: dict):
    dt = {np.dtype("float32"): "F32", np.dtype("float16"): "F16"}
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        b = arr.tobytes()
        header[name] = {"dtype": dt[arr.dtype], "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    raw = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)))
        f.write(raw)
        for b in blobs:
            f.write(b)


def _read_tensor(d: Path, name: str) -> np.ndarray:
    for fp in sorted(d.glob("*.safetensors")):
        header, base = read_header(fp)
        if name in header:
            meta = header[name]
            s, e = meta["data_offsets"]
            with open(fp, "rb") as f:
                f.seek(base + s)
                buf = f.read(e - s)
            dt = {"F32": np.float32, "F16": np.float16}[meta["dtype"]]
            return np.frombuffer(buf, dtype=dt).reshape(meta["shape"])
    raise KeyError(name)


@pytest.fixture(scope="module")
def export(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("export")
    merges = _train_bpe(WORDS, 60)
    tok = _tokenizer_json(merges)
    (d / "tokenizer.json").write_text(json.dumps(tok, indent=2, ensure_ascii=False))
    n_base = len(tok["model"]["vocab"])
    decoder = {str(a["id"]): {k: v for k, v in a.items() if k != "id"} for a in tok["added_tokens"]}
    for k, c in enumerate(EXTRA_DECODER_ONLY):
        decoder[str(n_base + len(ADDED) + k)] = {"content": c, "lstrip": False, "normalized": False, "rstrip": False,
                                                 "single_word": False, "special": True}
    (d / "tokenizer_config.json").write_text(json.dumps({
        "added_tokens_decoder": decoder, "eos_token": "<|im_end|>", "pad_token": "<|endoftext|>", "bos_token": None,
        "additional_special_tokens": ["<|im_start|>", "<|im_end|>", "<|image_pad|>"],
        "extra_special_tokens": {"image_token": "<|image_pad|>", "audio_token": "<|audio_pad|>"},
        "chat_template": TEMPLATE, "padding_side": "left", "tokenizer_class": "Qwen2Tokenizer"}, indent=2))
    (d / "chat_template.jinja").write_text(TEMPLATE)
    (d / "vocab.json").write_text(json.dumps(tok["model"]["vocab"], indent=4, ensure_ascii=False))
    (d / "merges.txt").write_text("\n".join(tok["model"]["merges"]) + "\n", encoding="utf-8")
    ids = {a["content"]: a["id"] for a in tok["added_tokens"]}
    n_tokens = n_base + len(ADDED) + len(EXTRA_DECODER_ONLY)
    n_rows = n_tokens + PAD_ROWS
    (d / "config.json").write_text(json.dumps({
        "architectures": ["Qwen3_5ForConditionalGeneration"], "eos_token_id": ids["<|im_end|>"],
        "pad_token_id": ids["<|endoftext|>"], "bos_token_id": None, "image_token_id": ids["<|image_pad|>"],
        "vision_start_token_id": ids["<|vision_start|>"], "vision_end_token_id": ids["<|vision_end|>"],
        "tie_word_embeddings": True,
        "text_config": {"vocab_size": n_rows, "eos_token_id": ids["<|endoftext|>"], "pad_token_id": ids["<|endoftext|>"],
                        "tie_word_embeddings": True, "hidden_size": HIDDEN},
        "vision_config": {"depth": 1, "hidden_size": 2}}, indent=2))
    (d / "generation_config.json").write_text(json.dumps({
        "bos_token_id": ids["<|endoftext|>"], "eos_token_id": [ids["<|im_end|>"], ids["<|endoftext|>"]],
        "pad_token_id": ids["<|endoftext|>"], "temperature": 0.7}))
    (d / "preprocessor_config.json").write_text(json.dumps({"patch_size": 16, "merge_size": 2}))
    rng = np.random.default_rng(0)
    emb = (np.arange(n_rows, dtype=np.float32)[:, None] * 10 + np.arange(HIDDEN, dtype=np.float32)[None, :])
    _write_st(d / "model.safetensors", {
        "model.language_model.embed_tokens.weight": emb,
        "model.language_model.layers.0.linear_attn.A_log": rng.random(3).astype(np.float32),
        "model.language_model.layers.0.mlp.weight": rng.random((HIDDEN, HIDDEN)).astype(np.float16),
        "model.visual.patch.weight": rng.random((2, 2)).astype(np.float16)})
    return d


def _ranks(tok_json) -> dict[tuple[str, str], int]:
    return {T.split_merge(m): r for r, m in enumerate(tok_json["model"]["merges"])}


def _encode(tok_json, text: str) -> list[int]:
    """Reference encoder (simplified pre-tokenizer, real BPE semantics); added tokens are not matched."""
    ranks, vocab = _ranks(tok_json), tok_json["model"]["vocab"]
    out = []
    for w in _pretokenize(text):
        out += [vocab[s] for s in T.bpe_encode_word(list(w), ranks)]
    return out


def _decode(tok_json, ids: list[int]) -> str:
    inv = {i: t for t, i in tok_json["model"]["vocab"].items()}
    return b"".join(T.token_bytes(inv[i]) for i in ids).decode("utf-8", "replace")


CORPUS = ["the cyst is benign", " answer: normal lesion", "rationale cystic"]


@pytest.fixture(scope="module")
def trimmed(export, tmp_path_factory):
    out = tmp_path_factory.mktemp("trimmed")
    tok = json.loads((export / "tokenizer.json").read_text())
    corpus_ids = {i for s in CORPUS for i in _encode(tok, s)}
    plan = T.plan_keep(tok, T.added_tokens(export), T.embedding_rows(export), corpus_ids,
                       T.referenced_ids(export).values())
    report = T.write_trimmed(export, out, plan)
    return out, plan, report


# ----------------------------------------------------------------------------------------------------------- tests
def test_margin_test_accepts_partial_characters_of_allowed_text_only():
    m = T.MarginTest()
    assert m(b"Hello, world!\n") and m(" cyst".encode())
    assert m("αβ".encode()) and m("≤".encode()) and m("naïve".encode()) and m("µm ±".encode())
    assert m(b" \xce") and m(b"\xb1\xce")                  # space + head of alpha; tail of alpha + head of the next
    assert m("≤".encode()[1:2])                            # piece strictly inside a 3-byte allowed character
    assert not m("中".encode()) and not m("中".encode()[:2]) and not m("при".encode())
    assert not m(b"\xff") and not m(b"")
    assert T.MarginTest(T.ASCII_ONLY_RANGES)(b"abc") and not T.MarginTest(T.ASCII_ONLY_RANGES)("α".encode())


def test_bpe_reference_matches_greedy_lowest_rank_semantics():
    ranks = {("a", "b"): 0, ("b", "c"): 1, ("ab", "c"): 2, ("a", "a"): 3}
    assert T.bpe_encode_word(list("abc"), ranks) == ["abc"]
    assert T.bpe_encode_word(list("bcab"), ranks) == ["bc", "ab"]
    assert T.bpe_encode_word(list("aaa"), ranks) == ["aa", "a"]          # leftmost on ties


def test_merge_closure_keeps_every_parent():
    merges = ["a b", "ab c", "x y", "xy z"]
    closed = T.merge_closure({"abc", "q"}, T.merges_by_result(merges))
    assert closed == {"abc", "ab", "a", "b", "c", "q"}
    assert T.filter_merges(merges, closed) == ["a b", "ab c"]


def test_remap_token_ids_handles_nesting_lists_and_vocab_size():
    cfg = {"eos_token_id": [5, 7], "text_config": {"pad_token_id": 7, "vocab_size": 99, "bos_token_id": None},
           "vision_config": {"x": {"image_token_id": 5}}, "tie_word_embeddings": True}
    out = T.remap_token_ids(cfg, {5: 0, 7: 1}, 2)
    assert out == {"eos_token_id": [0, 1], "text_config": {"pad_token_id": 1, "vocab_size": 2, "bos_token_id": None},
                   "vision_config": {"x": {"image_token_id": 0}}, "tie_word_embeddings": True}
    with pytest.raises(KeyError):
        T.remap_token_ids({"eos_token_id": 9}, {5: 0})


def test_plan_keeps_corpus_specials_bytes_margin_and_drops_unused_scripts(export, trimmed):
    out, plan, report = trimmed
    tok = json.loads((export / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    kept = {t for t, i in vocab.items() if i in set(plan.keep)}
    assert all(T.BYTE_ENCODER[b] in kept for b in range(256))
    assert T.bytes_token(" cyst".encode()) in kept and T.bytes_token("αβγ".encode()) in kept
    dropped = set(vocab) - kept
    assert dropped and all(not T.MarginTest()(T.token_bytes(t)) for t in dropped)
    assert any("中".encode() in T.token_bytes(t) for t in dropped)
    added = T.added_tokens(export)
    assert set(added) <= set(plan.keep) and "<|audio_pad|>" in added.values()
    n_rows = T.embedding_rows(export)
    assert plan.keep[-1] < n_rows - PAD_ROWS              # padding rows never kept
    assert plan.keep == sorted(plan.keep) and len(set(plan.keep)) == len(plan.keep)
    assert report["kept"] == len(plan.keep) and report["reasons"]["corpus"] > 0


def test_corpus_and_margin_text_encode_identically_and_other_text_still_round_trips(export, trimmed):
    out, plan, _ = trimmed
    old = json.loads((export / "tokenizer.json").read_text())
    new = json.loads((out / "tokenizer.json").read_text())
    remap = plan.remap
    rng = random.Random(0)
    alphabet = "abcdefghijklmnopqrstuvwxyz .,:;()[]{}\"'0123456789αβγμ≤≥±°µ–"
    margin_texts = ["".join(rng.choice(alphabet) for _ in range(rng.randint(1, 40))) for _ in range(300)]
    for s in CORPUS + margin_texts + [w for w in WORDS if T.MarginTest()(w.encode())]:
        o = _encode(old, s)
        assert [remap[i] for i in o] == _encode(new, s), s
        assert _decode(new, _encode(new, s)) == _decode(old, o) == s
    for s in ["中文", " 中国", "привет"]:                   # removed scripts: different (byte) ids, same text
        o, n = _encode(old, s), _encode(new, s)
        assert _decode(new, n) == _decode(old, o) == s
        assert len(n) > len(o)


def test_trimmed_files_are_consistent(export, trimmed):
    out, plan, _ = trimmed
    remap = plan.remap
    n = len(plan.keep)
    tok = json.loads((out / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    assert sorted(vocab.values()) == list(range(len(vocab)))
    assert [a["id"] for a in tok["added_tokens"]] == list(range(len(vocab), len(vocab) + len(ADDED)))
    for m in tok["model"]["merges"]:
        a, b = T.split_merge(m)
        assert a in vocab and b in vocab and a + b in vocab
    old_merges = json.loads((export / "tokenizer.json").read_text())["model"]["merges"]
    assert tok["model"]["merges"] == [m for m in old_merges if m in set(tok["model"]["merges"])]   # order kept
    assert json.loads((out / "vocab.json").read_text()) == vocab
    assert [ln for ln in (out / "merges.txt").read_text(encoding="utf-8").split("\n") if ln] == tok["model"]["merges"]
    tcfg = json.loads((out / "tokenizer_config.json").read_text())
    assert sorted(int(k) for k in tcfg["added_tokens_decoder"]) == list(range(len(vocab), n))
    assert tcfg["chat_template"] == TEMPLATE and (out / "chat_template.jinja").read_bytes() == (export / "chat_template.jinja").read_bytes()
    cfg_old = json.loads((export / "config.json").read_text())
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["text_config"]["vocab_size"] == n
    assert cfg["image_token_id"] == remap[cfg_old["image_token_id"]] and cfg["bos_token_id"] is None
    assert cfg["text_config"]["eos_token_id"] == remap[cfg_old["text_config"]["eos_token_id"]]
    gen = json.loads((out / "generation_config.json").read_text())
    assert set(gen) == {"bos_token_id", "eos_token_id", "pad_token_id"}          # sampling field dropped
    assert (out / "preprocessor_config.json").read_bytes() == (export / "preprocessor_config.json").read_bytes()
    assert json.loads((out / "vocab_remap.json").read_text())["keep"] == plan.keep


def test_weights_slice_embedding_rows_and_keep_everything_else_byte_exact(export, trimmed):
    out, plan, _ = trimmed
    name = "model.language_model.embed_tokens.weight"
    old, new = _read_tensor(export, name), _read_tensor(out, name)
    assert new.shape == (len(plan.keep), HIDDEN)
    assert np.array_equal(new, old[plan.keep])
    for n in ("model.language_model.layers.0.linear_attn.A_log", "model.language_model.layers.0.mlp.weight",
              "model.visual.patch.weight"):
        a, b = _read_tensor(export, n), _read_tensor(out, n)
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
    dtypes = {n: dt for n, dt, *_ in iter_tensors(sorted(out.glob("*.safetensors")))}
    assert dtypes["model.language_model.layers.0.linear_attn.A_log"] == "F32"


def test_sharded_row_slicing_writes_consistent_index(tmp_path):
    from package.safetensors_io import write_sharded
    src = tmp_path / "src"
    src.mkdir()
    emb = np.arange(40, dtype=np.float32).reshape(10, 4)
    _write_st(src / "a.safetensors", {"embed_tokens.weight": emb, "w": np.ones(300, np.float32)})
    out = tmp_path / "out"
    out.mkdir()
    rows = [0, 1, 2, 5, 9]
    files = write_sharded(sorted(src.glob("*.safetensors")), out, keep=lambda n: True, max_shard_bytes=600,
                          row_select={"embed_tokens.weight": rows})
    assert len(files) == 2
    idx = json.loads((out / "model.safetensors.index.json").read_text())
    assert idx["metadata"]["total_size"] == 5 * 16 + 1200
    assert np.array_equal(_read_tensor(out, "embed_tokens.weight"), emb[rows])
    with pytest.raises(ValueError):
        write_sharded(sorted(src.glob("*.safetensors")), out, keep=lambda n: True,
                      row_select={"embed_tokens.weight": [3, 2]})


def test_toy_tied_model_greedy_decoding_is_identical_unless_argmax_was_removed(export, trimmed):
    """Toy LM: hidden = tanh(W @ mean(embeddings of the context)); logits = E @ hidden (tied). Integer-valued weights
    and float64 keep every dot product exact, so kept logits are bit-identical after slicing."""
    out, plan, _ = trimmed
    rng = np.random.default_rng(1)
    name = "model.language_model.embed_tokens.weight"
    e_old = rng.integers(-3, 4, size=_read_tensor(export, name).shape).astype(np.float64)
    e_new = e_old[plan.keep]
    w = rng.integers(-2, 3, size=(HIDDEN, HIDDEN)).astype(np.float64)
    keep_set, remap = set(plan.keep), plan.remap

    def step(emb, ctx):
        h = np.round(np.tanh(w @ emb[ctx].mean(0)) * 8)
        return emb @ h

    tok = json.loads((export / "tokenizer.json").read_text())
    agree = diverged_on_removed = 0
    for s in CORPUS + ["benign cyst", "normal"]:
        ctx_old = _encode(tok, s)
        ctx_new = [remap[i] for i in ctx_old]
        for _ in range(8):
            lo, ln = step(e_old, ctx_old), step(e_new, ctx_new)
            assert np.array_equal(ln, lo[plan.keep])                      # kept logits bit-identical
            a = int(np.argmax(lo))
            if a not in keep_set:
                diverged_on_removed += 1
                break
            assert plan.keep[int(np.argmax(ln))] == a                    # same greedy token
            agree += 1
            ctx_old, ctx_new = ctx_old + [a], ctx_new + [remap[a]]
    assert agree > 0 and agree + diverged_on_removed > 0


def test_template_literals_decode_jinja_escapes():
    lits = T.template_literals("{{- '<|im_start|>' + m.role + '\\n' }}{{ \"a\\tb\" }}{{ 'αβ' }}")
    assert lits == ["<|im_start|>", "\n", "a\tb", "αβ"]


def test_compare_predictions_counts_and_locates_differences(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    a.write_text("\n".join(json.dumps({"id": i, "raw": r}) for i, r in [("1", "x"), ("2", "hello world")]) + "\n")
    b.write_text("\n".join(json.dumps({"id": i, "raw": r}) for i, r in [("1", "x"), ("2", "hello there")]) + "\n")
    res = T.compare_predictions(a, b)
    assert res["compared"] == 2 and res["identical"] == 1 and res["different"] == 1
    assert res["examples"][0]["first_diff_char"] == 6


def test_track3_multiplier():
    assert T.track3_multiplier(4.66e9) == pytest.approx(1.0)
    assert T.track3_multiplier(852_985_920) == pytest.approx((4.66e9 / 852_985_920) ** 0.1)


# --------------------------------------------------------------------------- cross-checks with the real tokenizers
def test_reference_bpe_matches_tokenizers_library_and_trimmed_tokenizer_is_identical(export, trimmed):
    tokenizers = pytest.importorskip("tokenizers")
    out, plan, _ = trimmed
    old = tokenizers.Tokenizer.from_file(str(export / "tokenizer.json"))
    new = tokenizers.Tokenizer.from_file(str(out / "tokenizer.json"))
    old_json = json.loads((export / "tokenizer.json").read_text())
    rng = random.Random(1)
    alphabet = "abcdefghijklmnopqrstuvwxyz αβγμ≤"
    texts = CORPUS + ["".join(rng.choice(alphabet) for _ in range(30)) for _ in range(200)]
    for s in texts:
        if "  " in s:
            continue                                 # the simplified reference pre-tokenizer differs on runs of spaces
        assert old.encode(s, add_special_tokens=False).ids == _encode(old_json, s), s
    stats = T.prove_corpus(old, new, plan.remap, [("t", s) for s in texts + ["中文 привет", "<|im_start|>user\nq<|im_end|>"]],
                           log=lambda m: None)
    assert stats["strings"] == len(texts) + 2
    assert stats["encode_mismatch"] == 1                                   # only the CJK/Cyrillic string differs
    assert stats["decode_mismatch"] == 0 and stats["roundtrip_not_input"] == 0
    v = T.prove_vocab(old, new, plan.keep)
    assert v["token_string_mismatch"] == 0 and v["decode_mismatch"] == 0
    assert v["new_vocab_size"] == len(plan.keep) - len(EXTRA_DECODER_ONLY)  # decoder-only tokens live in tokenizer_config


def test_compare_tokens_reports_divergence_step_margin_and_removed_argmax(tmp_path):
    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    rows_a = [{"id": "1", "raw": "xy", "ids": [5, 6], "top": [[[5, -0.1], [7, -3.0]], [[6, -0.5], [8, -0.50001]]]},
              {"id": "2", "raw": "z", "ids": [9], "top": [[[9, -0.2], [5, -2.0]]]}]
    rows_b = [{"id": "1", "raw": "xq", "ids": [5, 8], "top": [[[5, -0.1], [7, -3.0]], [[8, -0.5], [6, -0.50002]]]},
              {"id": "2", "raw": "z", "ids": [9], "top": [[[9, -0.2], [5, -2.0]]]}]
    a.write_text("".join(json.dumps(r) + "\n" for r in rows_a))
    b.write_text("".join(json.dumps(r) + "\n" for r in rows_b))
    res = T.compare_tokens(a, b, keep=[5, 6, 7, 8])
    assert res["compared"] == 2 and res["identical_ids"] == 1 and res["n_diverged"] == 1
    d = res["diverged"][0]
    assert d["step"] == 1 and d["a_token"] == 6 and d["b_token"] == 8 and d["a_token_removed"] is False
    assert d["a_margin"] == pytest.approx(1e-5) and res["removed_argmax_steps"] == 1        # token 9 is not kept


# ------------------------------------------------------------------------------------- proof 6 request construction
def _greedy_rows(tmp_path):
    from PIL import Image
    p = tmp_path / "img.png"
    Image.new("L", (300, 200), 128).save(p)
    gt = {"body_part": "chest", "medical_domain": "pulmonology", "modality": "x-ray", "specimen": "human"}
    p1 = [{"id": "a", "question": "Which finding is shown?", "task": "classification | pneumonia", "image": str(p)}]
    p2 = [{"id": "m", "question": "q", "metadata_gt": gt, "image": str(p)}]
    return p1, p2, gt


def _parts(conv):
    content = conv[-1]["content"]
    img = next(c["image_pil"] for c in content if c["type"] == "image_pil")
    txt = next(c["text"] for c in content if c["type"] == "text")
    return img, txt


def test_greedy_requests_legacy_protocol_is_unchanged(tmp_path):
    """--protocol legacy (the default) reproduces the rc0 identity runs: tags prompt + system, pad_to_512, 2,048 / 512
    new tokens, max_model_len 16,384 / 8,192, Pass-2 fields in the item's own order."""
    from eval import metadata_eval as me
    from eval.harness_replica.prompts import build_messages
    p1, p2, gt = _greedy_rows(tmp_path)
    convs, spec = T.greedy_requests(p1, 1, "legacy")
    img, txt = _parts(convs[0])
    want = build_messages(p1[0]["question"], p1[0]["task"], container="tags", system=True)
    assert convs[0][0] == want[0] and txt == want[-1]["content"] and img.size == (512, 512)
    assert spec == {"max_model_len": 16384, "max_tokens": 2048, "chat_template_kwargs": None}
    convs, spec = T.greedy_requests(p2, 2, "legacy")
    img, txt = _parts(convs[0])
    assert txt == me.OFFICIAL_PASS2.format(fields=me.official_fields(gt)) and img.size == (512, 512)
    assert spec == {"max_model_len": 8192, "max_tokens": 512, "chat_template_kwargs": None}


def test_greedy_requests_official_protocol_matches_run_official(tmp_path):
    """--protocol official: what eval.harness_replica.run_official / package.dry_run send (original image, Pass-1
    stand-in, Pass-2 fields in the brief's order), 4,096 new tokens, max_model_len 16,384, enable_thinking false."""
    from eval.harness_replica.prompts import pass1_messages, pass2_messages
    from eval.harness_replica.run_official import ordered_fields
    p1, p2, gt = _greedy_rows(tmp_path)
    convs, spec = T.greedy_requests(p1, 1, "official")
    img, txt = _parts(convs[0])
    want = pass1_messages(p1[0]["question"], p1[0]["task"])
    assert convs[0][0] == want[0] and txt == want[-1]["content"] and img.size == (300, 200) and img.mode == "RGB"
    assert spec == {"max_model_len": 16384, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}}
    convs, spec = T.greedy_requests(p2, 2, "official")
    img, txt = _parts(convs[0])
    assert len(convs[0]) == 1 and txt == pass2_messages(ordered_fields(gt))[-1]["content"] and img.size == (300, 200)
    assert "for this example: modality, specimen, body part, medical domain" in txt
    assert spec["max_tokens"] == 4096 and spec["max_model_len"] == 16384
    with pytest.raises(ValueError):
        T.greedy_requests(p1, 1, "other")


def test_greedy_engine_args_follow_the_protocol():
    """legacy keeps the envs/train workaround (triton GDN prefill); official uses vLLM's default kernel, as the
    mmbu_eval.yaml settings do, unless a backend is named."""
    assert T.greedy_engine_extra("legacy", None) == {"gdn_prefill_backend": "triton"}
    assert T.greedy_engine_extra("official", None) == {}
    assert T.greedy_engine_extra("official", "triton") == {"gdn_prefill_backend": "triton"}
    assert T.greedy_engine_extra("legacy", "default") == {}


# ------------------------------------------------------------------------------- rank-prefix margin (strategy S6)
def _rank_args(export):
    tok = json.loads((export / "tokenizer.json").read_text())
    corpus_ids = {i for s in CORPUS for i in _encode(tok, s)}
    return tok, (tok, T.added_tokens(export), T.embedding_rows(export), corpus_ids,
                 list(T.referenced_ids(export).values()))


def _applied_ranks(word: list[str], ranks: dict) -> list[int]:
    """Ranks of the merges the reference BPE applies to one pre-token."""
    syms, used = list(word), []
    while len(syms) > 1:
        cands = [(ranks[p], i) for i, p in enumerate(zip(syms, syms[1:])) if p in ranks]
        if not cands:
            break
        r, i = min(cands)
        used.append(r)
        syms[i:i + 2] = [syms[i] + syms[i + 1]]
    return used


def test_rank_prefix_keeps_the_first_merges_corpus_bytes_and_specials(export):
    tok, args = _rank_args(export)
    merges, inv = tok["model"]["merges"], {i: t for t, i in tok["model"]["vocab"].items()}
    plan = T.plan_keep(*args, margin_ranges=(), rank_merges=20)
    kept = {inv[i] for i in plan.keep if i in inv}
    assert {a + b for a, b in map(T.split_merge, merges[:20])} <= kept
    assert all(T.BYTE_ENCODER[b] in kept for b in range(256))
    assert {inv[i] for s in CORPUS for i in _encode(tok, s)} <= kept
    assert set(T.added_tokens(export)) <= set(plan.keep)
    assert T.merge_closure(kept, T.merges_by_result(merges)) == kept          # closed under merge parents
    assert T.filter_merges(merges, kept)[:20] == merges[:20]                   # the prefix survives in order
    assert plan.rank_merges == 20 and "rank_prefix" in plan.reasons
    sizes = [len(T.plan_keep(*args, margin_ranges=(), rank_merges=n).keep) for n in (0, 10, 20, 40, len(merges))]
    assert sizes == sorted(sizes) and sizes[0] < sizes[-1]
    assert sizes[-1] == T.embedding_rows(export) - PAD_ROWS                    # the whole prefix keeps every token
    with pytest.raises(ValueError):
        T.plan_keep(*args, margin_ranges=(), rank_merges=len(merges) + 1)


def test_plan_for_rows_picks_the_largest_prefix_under_the_budget(export):
    tok, args = _rank_args(export)
    n_merges = len(tok["model"]["merges"])
    floor = len(T.plan_keep(*args, margin_ranges=(), rank_merges=0).keep)
    for target in (floor, floor + 7, floor + 12):
        plan = T.plan_for_rows(*args, target)
        assert len(plan.keep) <= target
        n = plan.rank_merges
        assert n == n_merges or len(T.plan_keep(*args, margin_ranges=(), rank_merges=n + 1).keep) > target
    assert T.plan_for_rows(*args, 10 ** 6).rank_merges == n_merges
    with pytest.raises(ValueError):
        T.plan_for_rows(*args, floor - 1)


def test_rank_prefix_trim_encodes_corpus_and_prefix_text_identically_and_proves_closure(export, tmp_path):
    tok, args = _rank_args(export)
    n = 15
    plan = T.plan_keep(*args, margin_ranges=(), rank_merges=n)
    out = tmp_path / "rank"
    report = T.write_trimmed(export, out, plan)
    assert report["rank_merges"] == n and json.loads((out / "vocab_remap.json").read_text())["rank_merges"] == n
    new = json.loads((out / "tokenizer.json").read_text())
    remap, ranks = plan.remap, _ranks(tok)
    rng = random.Random(1)
    texts = CORPUS + list(WORDS) + [" ".join(rng.sample(list(WORDS), 3)) for _ in range(50)]
    same = differ = 0
    for s in texts:
        o, m = _encode(tok, s), _encode(new, s)
        assert _decode(new, m) == _decode(tok, o) == s                    # every text still round-trips (bytes kept)
        if s in CORPUS or all(r < n for w in _pretokenize(s) for r in _applied_ranks(list(w), ranks)):
            assert [remap[i] for i in o] == m, s                        # the guarantee: identical encodings
            same += 1
        elif [remap.get(i, -1) for i in o] != m:
            differ += 1
    assert same and differ                                               # both cases occur in the toy
    good = T.prove_closure(tok, new, n)
    assert good["ok"] and good["rank_prefix_intact"] and good["open_parents"] == 0
    assert good["unproduced_merged_tokens"] == 0 and good["merges_equal_filtered_source_order"]
    assert T.prove_closure(tok, json.loads((out / "tokenizer.json").read_text()))["ok"]
    bad = json.loads(json.dumps(new))                    # drop a merged parent token: the closure is open
    parent = next(a for a, _ in map(T.split_merge, new["model"]["merges"]) if len(T.token_bytes(a)) > 1)
    del bad["model"]["vocab"][parent]
    r = T.prove_closure(tok, bad, n)
    assert not r["ok"] and r["open_parents"] >= 1
    cut = json.loads(json.dumps(new))                    # a missing prefix merge breaks the prefix guarantee
    cut["model"]["merges"] = cut["model"]["merges"][1:]
    r = T.prove_closure(tok, cut, n)
    assert not r["ok"] and not r["rank_prefix_intact"]


def test_msv_files_exclude_leaves_the_named_sets_out(tmp_path):
    for rel in ("v1cu/items_f_f2.jsonl", "v1cu/metadata_items_f2.jsonl", "unseen_v92/items.jsonl",
                "unseen_v92/metadata_items.jsonl", "new_v4.jsonl", "v1cu/panel/items.jsonl", "work/items.jsonl"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("")

    def names(fs):
        return sorted(str(p.relative_to(tmp_path)) for p in fs)

    assert names(T.msv_files(tmp_path)) == ["new_v4.jsonl", "unseen_v92/items.jsonl", "unseen_v92/metadata_items.jsonl",
                                            "v1cu/items_f_f2.jsonl", "v1cu/metadata_items_f2.jsonl"]
    assert names(T.msv_files(tmp_path, ["unseen_v92", "new_v4.jsonl"])) == ["v1cu/items_f_f2.jsonl",
                                                                             "v1cu/metadata_items_f2.jsonl"]


def _leave_out_corpus(tmp_path: Path):
    msv = tmp_path / "msv"
    (msv / "v1cu").mkdir(parents=True)
    rows = [{"id": "a-1", "dataset_id": "dset_a", "group": "g", "task": "classification | dset_a", "answer": "aardvark",
             "question": "Which aardvark?", "image": "/x/a.jpg"},
            {"id": "b-1", "dataset_id": "dset_b", "group": "g", "task": "classification | dset_b", "answer": "quokka",
             "question": "Which quokka?", "image": "/x/b.jpg"},
            {"id": "b-1-meta", "dataset_id": "dset_b", "group": "g", "image": "/x/b_m.jpg", "question": "Meta?",
             "metadata_gt": {"modality": "wombatography"}}]
    (msv / "v1cu" / "items_f_f2.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    sft = tmp_path / "sft" / "full.jsonl"
    sft.parent.mkdir()
    srows = [("s1", "dset_a", "pangolin"), ("s2", "dset_b", "narwhal"), ("s3", "dset_c", "axolotl")]
    sft.write_text("".join(json.dumps({"images": [f"/img/{d}/{s}.jpg"], "messages": [
        {"role": "user", "content": "<image>Name it."}, {"role": "assistant", "content": w}]}) + "\n" for s, d, w in srows))
    T.sft_meta_path(sft).write_text("".join(json.dumps({"sample_id": s, "dataset_id": d}) + "\n" for s, d, _ in srows))
    return msv, sft


def _corpus_text(msv, sft, **kw) -> str:
    def render(conv, add_generation_prompt=True, enable_thinking=None, tools=None):
        return json.dumps(conv, default=str)
    return "\n".join(s for _, s in T.iter_corpus(render, "", [sft], msv, **kw))


def test_exclude_datasets_leaves_every_msv_and_sft_row_of_the_named_datasets_out(tmp_path):
    msv, sft = _leave_out_corpus(tmp_path)
    assert T.sft_meta_path(sft) == sft.with_name("full.meta.jsonl")
    full = _corpus_text(msv, sft)
    assert all(w in full for w in ("aardvark", "quokka", "wombatography", "pangolin", "narwhal", "axolotl"))
    excluded = Counter()
    out = _corpus_text(msv, sft, exclude_datasets=["dset_b"], excluded=excluded)
    assert all(w in out for w in ("aardvark", "pangolin", "axolotl"))
    assert not any(w in out for w in ("quokka", "wombatography", "narwhal", "dset_b"))
    assert excluded == Counter({"msv:dset_b": 2, "sft:dset_b": 1})
    assert _corpus_text(msv, sft, exclude_datasets=["dset_b"], max_sft_rows=1).count("pangolin")  # quick runs still work


@pytest.mark.parametrize("meta_edit", ["short", "long", "misaligned", "missing"])
def test_exclude_datasets_stops_on_a_missing_or_misaligned_sidecar(tmp_path, meta_edit):
    msv, sft = _leave_out_corpus(tmp_path)
    meta = T.sft_meta_path(sft)
    lines = meta.read_text().splitlines(keepends=True)
    if meta_edit == "missing":
        meta.unlink()
    else:
        meta.write_text({"short": "".join(lines[:2]), "long": "".join(lines + lines[:1]),
                         "misaligned": "".join([lines[1], lines[0], lines[2]])}[meta_edit])
    with pytest.raises((ValueError, FileNotFoundError)):
        _corpus_text(msv, sft, exclude_datasets=["dset_b"])
    assert "narwhal" in _corpus_text(msv, sft)                          # without exclusions the sidecar is not read


def test_build_refuses_exclude_datasets_without_any_corpus_row(export, tmp_path):
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    msv, sft = _leave_out_corpus(tmp_path)
    with pytest.raises(ValueError, match="dset_typo"):
        T.main(["build", "--src", str(export), "--out", str(tmp_path / "out"), "--sft", str(sft), "--msv", str(msv),
                "--margin", "none", "--no-verify", "--exclude-datasets", "dset_b", "dset_typo"])
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("extra", [["--margin", "rank"], ["--margin", "rank", "--rank-merges", "5", "--rank-rows", "9"],
                                   ["--margin", "ascii", "--rank-rows", "9"]])
def test_rank_margin_cli_needs_exactly_one_budget(extra):
    with pytest.raises(SystemExit):
        T.main(["build", "--src", "a", "--out", "b", *extra])


# ---- untied embeddings (Qwen3.5-9B, Qwen3.6-35B-A3B) and a mixture-of-experts model (2026-12-20, MoE route) --------
E_MOE, K_MOE = 4, 2
EXPERTS = {"model.language_model.layers.0.mlp.experts.gate_up_proj": (E_MOE, 6, HIDDEN),
           "model.language_model.layers.0.mlp.experts.down_proj": (E_MOE, HIDDEN, 3),
           "model.language_model.layers.0.mlp.gate.weight": (E_MOE, HIDDEN)}


@pytest.fixture(scope="module")
def export_untied_moe(export, tmp_path_factory) -> Path:
    """The toy export, untied (its own lm_head, other values than the embedding) and with one MoE layer (fused routed
    experts and router, config num_experts / num_experts_per_tok) and package.export's export_base.json."""
    import shutil
    d = tmp_path_factory.mktemp("untied") / "export"
    shutil.copytree(export, d)
    tensors = {}
    for n, dt, sh, fp, s, e in iter_tensors([export / "model.safetensors"]):
        with open(fp, "rb") as f:
            f.seek(s)
            tensors[n] = np.frombuffer(f.read(e - s), {"F32": np.float32, "F16": np.float16}[dt]).reshape(sh)
    rng = np.random.default_rng(3)
    emb = tensors["model.language_model.embed_tokens.weight"]
    tensors["lm_head.weight"] = (-emb[:, ::-1] * 3 + 1).astype(np.float32)
    for n, shape in EXPERTS.items():
        tensors[n] = rng.random(shape).astype(np.float16)
    _write_st(d / "model.safetensors", tensors)
    cfg = json.loads((d / "config.json").read_text())
    cfg["tie_word_embeddings"] = cfg["text_config"]["tie_word_embeddings"] = False
    cfg["text_config"].update(num_experts=E_MOE, num_experts_per_tok=K_MOE)
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    (d / "export_base.json").write_text(json.dumps({"base": "toy", "fp32_suffix_dtypes": {
        "linear_attn.A_log": "F32", "linear_attn.norm.weight": "F32"}}))
    return d


@pytest.fixture(scope="module")
def trimmed_untied(export_untied_moe, tmp_path_factory):
    out = tmp_path_factory.mktemp("trimmed_untied")
    tok = json.loads((export_untied_moe / "tokenizer.json").read_text())
    corpus_ids = {i for s in CORPUS for i in _encode(tok, s)}
    plan = T.plan_keep(tok, T.added_tokens(export_untied_moe), T.embedding_rows(export_untied_moe), corpus_ids,
                       T.referenced_ids(export_untied_moe).values())
    report = T.write_trimmed(export_untied_moe, out, plan)
    return out, plan, report


def test_untied_trim_slices_embedding_and_lm_head_rows_and_keeps_the_experts(export_untied_moe, trimmed_untied):
    out, plan, report = trimmed_untied
    assert report["tied"] is False
    assert report["sliced_tensors"] == ["lm_head.weight", "model.language_model.embed_tokens.weight"]
    for n in ("model.language_model.embed_tokens.weight", "lm_head.weight"):
        old, new = _read_tensor(export_untied_moe, n), _read_tensor(out, n)
        assert new.shape == (len(plan.keep), HIDDEN) and np.array_equal(new, old[plan.keep])
    for n in list(EXPERTS) + ["model.language_model.layers.0.linear_attn.A_log"]:
        assert _read_tensor(out, n).tobytes() == _read_tensor(export_untied_moe, n).tobytes()
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["tie_word_embeddings"] is False and cfg["text_config"]["tie_word_embeddings"] is False
    assert cfg["text_config"]["vocab_size"] == len(plan.keep) and cfg["text_config"]["num_experts"] == E_MOE
    assert (out / "export_base.json").read_bytes() == (export_untied_moe / "export_base.json").read_bytes()


def test_untied_moe_prove_params_counts_both_matrices_and_active(export_untied_moe, trimmed_untied):
    out, plan, _ = trimmed_untied
    p = T.prove_params(export_untied_moe, out)
    removed_rows = T.embedding_rows(export_untied_moe) - len(plan.keep)
    assert p["removed"] == p["removed_active"] == 2 * removed_rows * HIDDEN and p["ok"]
    routed = E_MOE * 6 * HIDDEN + E_MOE * HIDDEN * 3
    for side in ("source", "trimmed"):
        s = p[side]
        assert s["moe"]["routed"] == routed and s["moe"]["num_experts"] == E_MOE and s["moe"]["top_k"] == K_MOE
        assert s["active"] == s["total"] - routed * (E_MOE - K_MOE) // E_MOE
        assert s["track3_multiplier"] == round(T.track3_multiplier(s["active"]), 5)
        assert s["track3_multiplier_total_basis"] == round(T.track3_multiplier(s["total"]), 5)
    assert p["multiplier_gain"] == round(T.track3_multiplier(p["trimmed"]["active"])
                                         / T.track3_multiplier(p["source"]["active"]) - 1, 5)


def test_dense_prove_params_is_unchanged(export, trimmed):
    out, _, _ = trimmed
    p = T.prove_params(export, out)
    assert set(p["source"]) == {"total", "active", "by_component", "track3_multiplier"} and p["ok"]
    assert p["source"]["active"] == p["source"]["total"] and "removed_active" not in p


def test_toy_untied_model_greedy_decoding_is_identical_unless_argmax_was_removed(export_untied_moe, trimmed_untied):
    """As the tied toy, with logits = lm_head @ hidden from a separate output matrix: the kept rows of both matrices are
    sliced together, so kept logits stay bit-identical."""
    out, plan, _ = trimmed_untied
    rng = np.random.default_rng(5)
    shape = _read_tensor(export_untied_moe, "lm_head.weight").shape
    e_old = rng.integers(-3, 4, size=shape).astype(np.float64)
    h_old = rng.integers(-3, 4, size=shape).astype(np.float64)
    e_new, h_new = e_old[plan.keep], h_old[plan.keep]
    w = rng.integers(-2, 3, size=(HIDDEN, HIDDEN)).astype(np.float64)
    keep_set, remap = set(plan.keep), plan.remap
    tok = json.loads((export_untied_moe / "tokenizer.json").read_text())
    agree = 0
    for s in CORPUS:
        ctx_old = _encode(tok, s)
        ctx_new = [remap[i] for i in ctx_old]
        for _ in range(6):
            lo = h_old @ np.round(np.tanh(w @ e_old[ctx_old].mean(0)) * 8)
            ln = h_new @ np.round(np.tanh(w @ e_new[ctx_new].mean(0)) * 8)
            assert np.array_equal(ln, lo[plan.keep])
            a = int(np.argmax(lo))
            if a not in keep_set:
                break
            assert plan.keep[int(np.argmax(ln))] == a
            agree += 1
            ctx_old, ctx_new = ctx_old + [a], ctx_new + [remap[a]]
    assert agree > 0


def test_trimmed_untied_moe_passes_the_track3_export_verify(trimmed_untied):
    out, _, _ = trimmed_untied
    rep = T._export_report(out)
    assert rep["ok"], rep["problems"]
    full = json.loads((out / "export_report.json").read_text())
    assert full["track3"]["basis"] == "active" and full["census"]["moe"]["num_experts"] == E_MOE


# ---- the list margin (Track 3's fixed list of 67,067 rows, 2026-12-25) ---------------------------------------------
def _list_ids(export: Path, words=("αβγ", " naïve", "normal")) -> list[int]:
    """The closed source ids of a few words that CORPUS does not hold, and the added tokens."""
    tok = json.loads((export / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    names = T.merge_closure({t for w in words for t in T.bpe_encode_word(list(T.bytes_token(w.encode())), _ranks(tok))},
                            T.merges_by_result(tok["model"]["merges"]))
    return sorted({vocab[t] for t in names} | set(T.added_tokens(export)))


def test_list_margin_keeps_the_list_the_corpus_and_the_bytes_and_nothing_else(export):
    tok, args = _rank_args(export)
    ids = _list_ids(export)
    plan = T.plan_keep(*args, margin_ranges=(), keep_list=ids)
    none = T.plan_keep(*args, margin_ranges=())
    assert set(plan.keep) == set(none.keep) | set(ids) and len(plan.keep) > len(none.keep)
    assert plan.reasons["keep_list"] > 0 and plan.reasons["merge_closure"] <= none.reasons["merge_closure"]     # the list is closed
    assert plan.rank_merges is None and "keep_list" not in none.reasons
    inv = {i: t for t, i in tok["model"]["vocab"].items()}
    kept = {inv[i] for i in plan.keep if i in inv}
    assert T.merge_closure(kept, T.merges_by_result(tok["model"]["merges"])) == kept
    merged = next(i for i in sorted(inv, reverse=True) if len(T.token_bytes(inv[i])) > 2 and i not in none.keep)
    opened = T.plan_keep(*args, margin_ranges=(), keep_list=[merged])          # a list without its parents is closed by the plan
    assert opened.reasons["merge_closure"] > none.reasons["merge_closure"]
    with pytest.raises(ValueError, match="keep-list ids outside the tokenizer"):
        T.plan_keep(*args, margin_ranges=(), keep_list=[*ids, 10 ** 6])


def test_list_margin_text_of_kept_rows_encodes_as_before_and_other_text_still_round_trips(export, tmp_path):
    tok, args = _rank_args(export)
    plan = T.plan_keep(*args, margin_ranges=(), keep_list=_list_ids(export))
    T.write_trimmed(export, tmp_path / "list", plan)
    new, keep, remap = json.loads((tmp_path / "list" / "tokenizer.json").read_text()), set(plan.keep), plan.remap
    rng, same, other = random.Random(7), 0, 0
    for s in CORPUS + ["αβγ", " naïve normal"] + [" ".join(rng.sample(list(WORDS), 3)) for _ in range(60)]:
        o, m = _encode(tok, s), _encode(new, s)
        assert _decode(new, m) == _decode(tok, o) == s
        if keep >= set(o):
            assert [remap[i] for i in o] == m, s
            same += 1
        else:
            assert len(m) > len(o), s                                     # smaller pieces, never more of a word lost
            other += 1
    assert same and other
    assert T.prove_closure(tok, new)["ok"]


def _wordlevel_ready():
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")


def test_build_with_a_list_records_the_list_and_every_training_file_that_the_proofs_read(export, tmp_path, monkeypatch):
    _wordlevel_ready()
    msv, sft = _leave_out_corpus(tmp_path)
    more = tmp_path / "sft" / "second.jsonl"
    more.write_text(json.dumps({"images": ["/img/dset_c/s9.jpg"], "messages": [
        {"role": "user", "content": "<image>Name it."}, {"role": "assistant", "content": "ocelot"}]}) + "\n")
    ids = _list_ids(export)
    (tmp_path / "ids.json").write_text(json.dumps(ids))
    monkeypatch.setattr(T, "prove_hf", lambda *a, **k: {     # a toy export has no real processor; proofs 1, 2, 4 and 5 run
        "autotokenizer_strings": 0, "autotokenizer_mismatch": 0, "len_new": 0, "special_ids": {}, "config_ids": {},
        "chat_template_byte_identical": True, "chat_template_renders": {"n": 0, "identical_text_and_remapped_ids": 0,
                                                                        "image_placeholder_positions_ok": 0}})
    monkeypatch.setattr(T, "_export_report", lambda *a: {"ok": True, "problems": []})
    out = tmp_path / "out"
    T.main(["build", "--src", str(export), "--out", str(out), "--sft", str(sft), str(more), "--msv", str(msv), "--margin", "list",
            "--keep-list", str(tmp_path / "ids.json")])
    rep = json.loads((out / "trim_report.json").read_text())
    assert rep["margin"] == "list" and rep["margin_ranges"] == [] and rep["kept_if_margin"]["list"] == rep["kept"]
    k = rep["keep_list"]
    assert (k["path"], k["ids"]) == (str(tmp_path / "ids.json"), len(ids)) and len(k["sha256"]) == 64
    assert k["rows_beyond_the_list"] == rep["kept"] - len(ids) > 0                 # the corpus and the bytes
    import hashlib
    assert rep["corpus"]["sft_files"] == [{"path": str(p), "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size,
                                          "lines": n} for p, n in ((sft, 3), (more, 1))]
    c = rep["proofs"]["corpus"]
    assert c["encode_mismatch"] == c["decode_mismatch"] == 0 and rep["proofs"]["closure"]["ok"] and rep["proofs"]["vocab"]["token_string_mismatch"] == 0
    old = json.loads((export / "tokenizer.json").read_text())
    need = {i for i in _encode(old, "ocelot")}                                     # a word of the second file only
    assert need <= set(json.loads((out / "vocab_remap.json").read_text())["keep"])


@pytest.mark.parametrize("text", ["{}", "[]", "[1, 1]", "[1, -2]", "[true]", '["a"]'])
def test_a_keep_list_must_be_a_list_of_different_ids(tmp_path, text):
    (tmp_path / "ids.json").write_text(text)
    with pytest.raises(ValueError, match="not a JSON list of different token ids"):
        T.read_keep_list(tmp_path / "ids.json")


@pytest.mark.parametrize("extra", [["--margin", "list"], ["--margin", "ascii", "--keep-list", "ids.json"], ["--keep-list", "ids.json"],
                                   ["--margin", "list", "--keep-list", "ids.json", "--rank-rows", "9"]])
def test_the_keep_list_belongs_to_the_list_margin(extra):
    with pytest.raises(SystemExit):
        T.main(["build", "--src", "a", "--out", "b", *extra])
