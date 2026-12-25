"""Trim the vocabulary of an HF Qwen3.5 export to the tokens our model needs (Track 3 parameter count P).

Track 3 scores S = (0.8T + 0.2C) * (4.66e9 / P)^0.1, where P counts all active parameters, vision included (brief of
2026-11-06). The organizers ruled (Discord, relayed by the user) that physically removing unused vocabulary rows
reduces the submitted P. Qwen3.5-0.8B ties its embeddings, so every removed row saves hidden_size parameters once;
an untied model (Qwen3.5-9B, Qwen3.6-35B-A3B) also loses the lm_head row. In a mixture-of-experts model the trim leaves
the routed experts untouched, so its active count (package.param_count) drops by exactly as much as its total
(prove_params checks both).

Kept token set K (ids of the source vocabulary):
  1. corpus: every token that any corpus string tokenizes to. The corpus is our SFT rows (sft/v6 and sft/v6r, every
     message and every conversation rendered through the chat template), the MSV items under msv/ (their strings and
     the Pass-1 / Pass-2 prompts built from them, rendered through the template), the prompt templates of
     eval/harness_replica/prompts.py and eval/metadata_eval.py, and the chat template's literals and branch renders.
     No dev-set text is read (the MSV and SFT sets are ours, decontaminated against dev). `--exclude-datasets` leaves
     every MSV row and every SFT row (by the line-aligned <file>.meta.jsonl) of the named datasets out (leave-out
     tests: the text of those datasets is then unseen by the vocabulary choice, as hidden text would be).
  2. referenced: every added/special token (tokenizer.json and tokenizer_config.json), and every token id named by
     config.json (any nested *_token_id), generation_config.json, special_tokens_map.json and the processor configs.
  3. bytes: the 256 byte-level base tokens.
  4. margin: every token whose bytes are a contiguous piece of UTF-8 text over MARGIN_RANGES (ASCII whitespace and
     printable ASCII, Latin-1, Greek, general punctuation, super/subscripts, letterlike symbols, number forms,
     arrows, mathematical operators). Partial-character tokens (a character cut at a token edge) count, so ANY
     NFC-normalized text made only of these characters tokenizes exactly as before, whether we have seen it or not.
     Alternative margin 'rank' (strategy row S6, vocabulary half): instead of character ranges, the results of the
     first N merges by BPE rank (`--rank-merges N`, or `--rank-rows R` for the largest N whose plan keeps at most R
     rows). BPE learns merges in order of pair frequency, so the prefix holds the most frequent tokens of the
     tokenizer's own training text. Guarantee (proof `closure`): the trimmed merge list starts with the source's
     first N merges, so any text whose source encoding applies only merges of rank < N encodes exactly as before;
     other text that is not in the corpus can encode differently (always into kept tokens: the bytes stay).
     Alternative margin 'list' (`--keep-list FILE`): the source ids of a fixed JSON list, whose path, sha256 and size
     go into the report. Guarantee (proof `closure`): the kept rows are closed under merge parents, so any text whose
     source encoding uses only kept rows encodes exactly as before; other text is split into smaller kept pieces.
     The corpus is still read and kept whole: a text of ours that needs a row outside the list adds that row.
  5. closure: both parents of every kept merged token, recursively (byte-level BPE builds each token by one merge).
Merges are kept iff their result and both parents are kept, in the source order, so ranks keep their relative order.
Ids are remapped contiguously in source order (base tokens first, then the added tokens); embedding rows past the
tokenizer (vocab padding) carry no token and are dropped.

Why corpus encodings are unchanged (proved per string by `verify`): BPE repeatedly applies, within each pre-token,
the applicable merge of lowest rank (leftmost on ties). Every merge the source tokenizer applies to a corpus string
builds a node of the merge tree of a kept output token, so by the closure its result and parents are kept and the
merge survives. At each step the trimmed tokenizer's applicable merges are a subset of the source's that still
contains the source's choice, with the same relative ranks, so it makes the same choice; when the source stops, the
trimmed one has no applicable merge either. The final strings are the same and map to remapped ids. Normalizer,
pre-tokenizer, post-processor and decoder are unchanged, and the chat template stays byte-identical.

Why greedy outputs are unchanged: kept rows are copied byte-exactly, so the hidden states are identical and each kept
token's logit is the dot product of the same vectors; greedy decoding picks the same token unless the source argmax
was a removed token (or kernel-level numerical noise from the smaller vocabulary GEMM breaks an exact tie).

  # build + proofs 1-5 (CPU; Env A has tokenizers / transformers; proof 5 = closure)
  source envs/train/env.sh && uv run --project envs/train --no-sync python -m train.trim_vocab build \\
      --src /home/prachh/work/mmbu/ckpt/kd96_t3_08b_v6/export --out /home/prachh/work/mmbu/release/trim/kd96_t3_08b_v6
  # rank-prefix margin at a row budget (largest merge prefix whose plan keeps <= 65,536 rows); every unseen-source or
  # OOD set kept out of the corpus, the proxies AND the sets holding their datasets (ood_v1 / ood_v2 hold 9 of
  # unseen_v92's 10), so that the proxy text stays unseen by the vocabulary choice
  ... python -m train.trim_vocab build --margin rank --rank-rows 65536 \\
      --msv-exclude ood_v1 ood_v2 v0_unseen unseen_v91 unseen_v92 ...
  # a fixed list of rows (Track 3's 67,067): every training file of the model under --sft, so that the proofs cover it
  ... python -m train.trim_vocab build --margin list --keep-list <ids.json> --sft <every training file> \\
      --msv-exclude unseen_v91 unseen_v92 new_v9_ext7 ...
  # leave-out test: the same, with every SFT and MSV row of some MSV-ID datasets left out too (their items become
  # unseen text for the vocabulary choice; verify needs the same --exclude-datasets)
  ... python -m train.trim_vocab build --margin rank --rank-rows 32768 --msv-exclude ... --exclude-datasets <ids> ...
  # proofs 1-5 again on an existing trimmed export
  ... python -m train.trim_vocab verify --src <export> --out <trimmed>
  # proof 6: compare greedy predictions of the source and the trimmed model (any env)
  uv run python -m train.trim_vocab compare --a preds_src.jsonl --b preds_trim.jsonl
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator

from eval import vllm_env  # noqa: F401  (vLLM usage statistics off; before vLLM is imported)

SFT_DEFAULT = (Path("/home/prachh/work/mmbu/sft/v6/full.jsonl"), Path("/home/prachh/work/mmbu/sft/v6r/full.jsonl"))
MSV_DEFAULT = Path("/home/prachh/work/mmbu/msv")
TRACK3_P_REF = 4.66e9
TRACK3_EXPONENT = 0.1

MARGIN_RANGES = (
    (0x09, 0x0D, "ASCII whitespace"),
    (0x20, 0x7E, "printable ASCII"),
    (0xA0, 0xFF, "Latin-1 Supplement"),
    (0x0370, 0x03FF, "Greek and Coptic"),
    (0x2000, 0x206F, "General Punctuation"),
    (0x2070, 0x209F, "Superscripts and Subscripts"),
    (0x2100, 0x214F, "Letterlike Symbols"),
    (0x2150, 0x218F, "Number Forms"),
    (0x2190, 0x21FF, "Arrows"),
    (0x2200, 0x22FF, "Mathematical Operators"),
)
ASCII_ONLY_RANGES = MARGIN_RANGES[:2]

# files copied byte-identically from the source export (when present); export_base.json (package.export.BASE_DTYPES,
# written for a base such as Qwen3.6-35B-A3B that stores linear_attn.A_log / norm.weight in BF16) tells the trimmed
# copy's export verify which dtypes those tensors keep
COPY_VERBATIM = ("chat_template.jinja", "preprocessor_config.json", "video_preprocessor_config.json",
                 "processor_config.json", "special_tokens_map.json", "LICENSE", "export_base.json")
EMBED_SUFFIX = "embed_tokens.weight"
LM_HEAD = "lm_head.weight"


def track3_multiplier(p: int | float) -> float:
    return (TRACK3_P_REF / float(p)) ** TRACK3_EXPONENT


# ---------------------------------------------------------------------------------------------- byte-level alphabet
def bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / Qwen byte-level BPE alphabet: byte -> printable unicode character."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, map(chr, cs)))


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {c: b for b, c in BYTE_ENCODER.items()}


def token_bytes(tok: str) -> bytes | None:
    """Raw bytes of a byte-level token string, None if it has characters outside the byte alphabet."""
    try:
        return bytes(BYTE_DECODER[c] for c in tok)
    except KeyError:
        return None


def bytes_token(b: bytes) -> str:
    return "".join(BYTE_ENCODER[x] for x in b)


class MarginTest:
    """True for byte strings that are a contiguous piece of the UTF-8 encoding of some text over the allowed
    characters: an optional tail of one character, whole allowed characters, an optional head of one character (or a
    piece strictly inside one character)."""

    def __init__(self, ranges=MARGIN_RANGES):
        chars = [chr(c) for lo, hi, _ in ranges for c in range(lo, hi + 1)]
        self.allowed = frozenset(chars)
        enc = [ch.encode("utf-8") for ch in chars]
        self.heads = {e[:k] for e in enc for k in range(1, len(e))}
        self.tails = {e[k:] for e in enc for k in range(1, len(e))}
        self.inner = {e[i:j] for e in enc for i in range(1, len(e)) for j in range(i + 1, len(e))}

    def __call__(self, b: bytes) -> bool:
        if not b:
            return False
        if b in self.inner:
            return True
        n = len(b)
        for i in range(0, min(3, n) + 1):
            if i and b[:i] not in self.tails:
                continue
            for j in range(0, min(3, n - i) + 1):
                if j and b[n - j:] not in self.heads:
                    continue
                try:
                    s = b[i:n - j].decode("utf-8")
                except UnicodeDecodeError:
                    continue
                if all(ch in self.allowed for ch in s):
                    return True
        return False


# ------------------------------------------------------------------------------------------------------- BPE helpers
def split_merge(m) -> tuple[str, str]:
    """A tokenizer.json merge entry ("a b" string or [a, b] pair) as a pair. Byte-level tokens never contain a space."""
    if isinstance(m, str):
        a, b = m.split(" ")
        return a, b
    a, b = m
    return a, b


def merges_by_result(merges: Iterable) -> dict[str, list[tuple[str, str]]]:
    out: dict[str, list[tuple[str, str]]] = {}
    for m in merges:
        a, b = split_merge(m)
        out.setdefault(a + b, []).append((a, b))
    return out


def merge_closure(kept: set[str], by_result: dict[str, list[tuple[str, str]]]) -> set[str]:
    """Add both parents of every merge producing a kept token, recursively (all producing merges if several)."""
    out = set(kept)
    stack = list(kept)
    while stack:
        t = stack.pop()
        for pair in by_result.get(t, ()):
            for p in pair:
                if p not in out:
                    out.add(p)
                    stack.append(p)
    return out


def filter_merges(merges: list, kept_tokens: set[str]) -> list:
    """Merges whose result and both parents are kept, in source order (entries returned in their source format)."""
    out = []
    for m in merges:
        a, b = split_merge(m)
        if a in kept_tokens and b in kept_tokens and a + b in kept_tokens:
            out.append(m)
    return out


def bpe_encode_word(symbols: list[str], ranks: dict[tuple[str, str], int]) -> list[str]:
    """Reference byte-level BPE of one pre-token (HF tokenizers semantics: lowest rank first, leftmost on ties).
    Used by the unit tests and as an independent cross-check; production encoding uses the `tokenizers` library."""
    syms = list(symbols)
    while len(syms) > 1:
        best, pos = None, -1
        for i in range(len(syms) - 1):
            r = ranks.get((syms[i], syms[i + 1]))
            if r is not None and (best is None or r < best):
                best, pos = r, i
        if best is None:
            break
        syms[pos:pos + 2] = [syms[pos] + syms[pos + 1]]
    return syms


# ------------------------------------------------------------------------------------------------- token references
def _walk_token_ids(obj, path: str = "") -> Iterator[tuple[str, int]]:
    """(dotted path, id) for every *_token_id / *_token_ids value in a nested config."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if (k.endswith("_token_id") or k.endswith("_token_ids")) and v is not None:
                for x in (v if isinstance(v, list) else [v]):
                    if isinstance(x, int) and not isinstance(x, bool):
                        yield p, x
            else:
                yield from _walk_token_ids(v, p)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _walk_token_ids(v, f"{path}[{i}]")


def remap_token_ids(obj, remap: dict[int, int], new_vocab_size: int | None = None, path: str = ""):
    """Copy of a nested config with every *_token_id(s) remapped and every vocab_size set to new_vocab_size."""
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if (k.endswith("_token_id") or k.endswith("_token_ids")) and v is not None:
                def m(x):
                    if isinstance(x, int) and not isinstance(x, bool):
                        if x not in remap:
                            raise KeyError(f"{p} = {x} is not a kept token")
                        return remap[x]
                    return x
                out[k] = [m(x) for x in v] if isinstance(v, list) else m(v)
            elif k == "vocab_size" and new_vocab_size is not None and isinstance(v, int):
                out[k] = new_vocab_size
            else:
                out[k] = remap_token_ids(v, remap, new_vocab_size, p)
        return out
    if isinstance(obj, list):
        return [remap_token_ids(v, remap, new_vocab_size, f"{path}[{i}]") for i, v in enumerate(obj)]
    return obj


def _read_json(p: Path) -> dict | None:
    return json.loads(p.read_text()) if p.exists() else None


def added_tokens(src: Path) -> dict[int, str]:
    """id -> content of every added token (tokenizer.json added_tokens plus tokenizer_config added_tokens_decoder)."""
    out: dict[int, str] = {}
    tok = json.loads((src / "tokenizer.json").read_text())
    for a in tok.get("added_tokens", []):
        out[int(a["id"])] = a["content"]
    cfg = _read_json(src / "tokenizer_config.json") or {}
    for k, v in (cfg.get("added_tokens_decoder") or {}).items():
        if int(k) in out and out[int(k)] != v["content"]:
            raise ValueError(f"added token {k} differs: {out[int(k)]!r} vs {v['content']!r}")
        out[int(k)] = v["content"]
    return out


def referenced_ids(src: Path) -> dict[str, int]:
    """Every token id the export refers to, with where it came from."""
    tok = json.loads((src / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    added = added_tokens(src)
    by_content = {c: i for i, c in added.items()}
    by_content.update({t: i for t, i in vocab.items() if t not in by_content})
    refs: dict[str, int] = {f"added:{c}": i for i, c in added.items()}
    for name in ("config.json", "generation_config.json", "preprocessor_config.json", "video_preprocessor_config.json",
                 "processor_config.json"):
        cfg = _read_json(src / name)
        for p, i in _walk_token_ids(cfg or {}):
            refs[f"{name}:{p}"] = i
    for name in ("tokenizer_config.json", "special_tokens_map.json"):
        cfg = _read_json(src / name) or {}
        for key, val in cfg.items():
            if key in ("added_tokens_decoder", "chat_template"):
                continue
            vals = val.values() if isinstance(val, dict) else val if isinstance(val, list) else [val]
            for v in vals:
                content = v.get("content") if isinstance(v, dict) else v
                if isinstance(content, str) and content in by_content and (key.endswith("token") or key.endswith(
                        "tokens") or isinstance(val, dict)):
                    refs[f"{name}:{key}:{content}"] = by_content[content]
    tmpl = (src / "chat_template.jinja").read_text() if (src / "chat_template.jinja").exists() else ""
    for c, i in by_content.items():
        if i in added and c in tmpl:
            refs[f"chat_template:{c}"] = i
    return refs


# ----------------------------------------------------------------------------------------------------- the plan
@dataclass
class TrimPlan:
    keep: list[int]                                   # kept source ids, ascending; new id = index
    reasons: dict[str, int] = field(default_factory=dict)
    n_source_rows: int = 0
    n_source_tokens: int = 0
    kept_merges: int = 0
    source_merges: int = 0
    rank_merges: int | None = None                    # rank-prefix margin: the first N source merges are kept

    @property
    def remap(self) -> dict[int, int]:
        return {o: n for n, o in enumerate(self.keep)}


def plan_keep(tok_json: dict, added: dict[int, str], n_rows: int, corpus_ids: set[int], refs: Iterable[int],
              margin_ranges=MARGIN_RANGES, rank_merges: int | None = None, keep_list: Iterable[int] = ()) -> TrimPlan:
    """Kept ids for the corpus, referenced, byte and margin sets plus their merge closure. `rank_merges` = N adds the
    results of the first N source merges (rank-prefix margin; combine with margin_ranges=() for the pure prefix).
    `keep_list` adds source ids by name (list margin; combine with margin_ranges=()); added tokens in it are kept anyway."""
    vocab: dict[str, int] = tok_json["model"]["vocab"]
    merges = tok_json["model"]["merges"]
    if rank_merges is not None and not 0 <= rank_merges <= len(merges):
        raise ValueError(f"rank_merges {rank_merges} outside 0..{len(merges)}")
    inv = {i: t for t, i in vocab.items()}
    if len(inv) != len(vocab):
        raise ValueError("duplicate ids in the BPE vocab")
    unknown = [i for i in corpus_ids if i not in inv and i not in added]
    if unknown:
        raise ValueError(f"corpus ids outside the tokenizer: {unknown[:5]}")
    reasons: dict[str, int] = {}
    keep_tokens: set[str] = set()
    keep_added: set[int] = set(added)
    reasons["added_or_special"] = len(added)

    def add(name: str, toks: Iterable[str]):
        toks = set(toks)
        reasons[name] = len(toks - keep_tokens)
        keep_tokens.update(toks)

    add("corpus", (inv[i] for i in corpus_ids if i in inv))
    ref_base = {inv[i] for i in refs if i in inv}
    add("referenced_base", ref_base)
    add("byte_tokens", (t for t in vocab if len(token_bytes(t) or b"..") == 1))
    if len([t for t in vocab if len(token_bytes(t) or b"..") == 1]) != 256:
        raise ValueError("expected 256 single-byte base tokens")
    if margin_ranges:
        test = MarginTest(margin_ranges)
        add("margin", (t for t in vocab if (b := token_bytes(t)) is not None and test(b)))
    if rank_merges is not None:
        prefix = {a + b for a, b in map(split_merge, merges[:rank_merges])}
        missing = [t for t in prefix if t not in vocab]
        if missing:
            raise ValueError(f"merge results outside the vocab: {missing[:5]}")
        add("rank_prefix", prefix)
    keep_list = set(keep_list)
    if keep_list:
        bad = sorted(i for i in keep_list if i not in inv and i not in added)
        if bad:
            raise ValueError(f"keep-list ids outside the tokenizer: {bad[:5]}")
        add("keep_list", (inv[i] for i in keep_list if i in inv))
    closed = merge_closure(keep_tokens, merges_by_result(merges))
    reasons["merge_closure"] = len(closed - keep_tokens)
    keep_tokens = closed
    bad_refs = [i for i in refs if i not in inv and i not in added]
    if bad_refs:
        raise ValueError(f"referenced ids outside the tokenizer: {bad_refs[:5]}")
    keep = sorted({vocab[t] for t in keep_tokens} | keep_added)
    if keep and keep[-1] >= n_rows:
        raise ValueError(f"token id {keep[-1]} has no embedding row (rows={n_rows})")
    max_base = max((vocab[t] for t in keep_tokens), default=-1)
    if keep_added and min(keep_added) <= max_base:
        raise ValueError("added tokens interleave with base tokens; contiguous remap would reorder them")
    kept_merges = len(filter_merges(merges, keep_tokens))
    return TrimPlan(keep=keep, reasons=reasons, n_source_rows=n_rows, n_source_tokens=len(vocab) + len(added),
                    kept_merges=kept_merges, source_merges=len(merges), rank_merges=rank_merges)


def plan_for_rows(tok_json: dict, added: dict[int, str], n_rows: int, corpus_ids: set[int], refs: Iterable[int],
                  target_rows: int) -> TrimPlan:
    """Rank-prefix plan with the largest N whose kept rows are <= target_rows (rows grow monotonically with N: a
    longer prefix is a superset, and so is its closure). Raises if even N = 0 keeps more rows."""
    refs = list(refs)

    def plan(n: int) -> TrimPlan:
        return plan_keep(tok_json, added, n_rows, corpus_ids, refs, margin_ranges=(), rank_merges=n)

    lo_plan = plan(0)
    if len(lo_plan.keep) > target_rows:
        raise ValueError(f"the corpus, referenced and byte sets alone keep {len(lo_plan.keep)} rows > {target_rows}")
    lo, hi = 0, len(tok_json["model"]["merges"])
    hi_plan = plan(hi)
    if len(hi_plan.keep) <= target_rows:
        return hi_plan
    while hi - lo > 1:                                # invariant: plan(lo) fits, plan(hi) does not
        mid = (lo + hi) // 2
        p = plan(mid)
        if len(p.keep) <= target_rows:
            lo, lo_plan = mid, p
        else:
            hi = mid
    return lo_plan


# ------------------------------------------------------------------------------------------------------ writing
def _embedding_tensors(files: list[Path]) -> dict[str, tuple[str, list[int]]]:
    from package.safetensors_io import iter_tensors
    return {n: (dt, sh) for n, dt, sh, *_ in iter_tensors(files) if n.endswith(EMBED_SUFFIX) or n == LM_HEAD}


def embedding_rows(src: Path) -> int:
    files = sorted(src.glob("*.safetensors"))
    emb = {n: sh for n, (dt, sh) in _embedding_tensors(files).items() if n.endswith(EMBED_SUFFIX)}
    rows = {sh[0] for sh in emb.values()}
    if len(rows) != 1:
        raise ValueError(f"expected one embedding row count, got {emb}")
    return rows.pop()


def _tied(cfg: dict) -> bool:
    vals = {v for v in (cfg.get("tie_word_embeddings"), cfg.get("text_config", {}).get("tie_word_embeddings"))
            if v is not None}
    if len(vals) > 1:
        raise ValueError("inconsistent tie_word_embeddings")
    return bool(vals.pop()) if vals else False


def write_trimmed(src: Path, out: Path, plan: TrimPlan, extra_report: dict | None = None) -> dict:
    from package.safetensors_io import write_sharded

    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    remap = plan.remap
    n_new = len(plan.keep)

    # tokenizer.json
    tok = json.loads((src / "tokenizer.json").read_text())
    vocab = tok["model"]["vocab"]
    inv = {i: t for t, i in vocab.items()}
    new_vocab = {inv[o]: remap[o] for o in plan.keep if o in inv}
    kept_tokens = set(new_vocab)
    merges = filter_merges(tok["model"]["merges"], kept_tokens)
    tok["model"]["vocab"] = new_vocab
    tok["model"]["merges"] = merges
    for a in tok.get("added_tokens", []):
        a["id"] = remap[int(a["id"])]
    if isinstance(tok.get("padding"), dict) and "pad_id" in tok["padding"]:
        tok["padding"]["pad_id"] = remap[int(tok["padding"]["pad_id"])]
    pp = tok.get("post_processor")
    if isinstance(pp, dict) and isinstance(pp.get("special_tokens"), dict):
        for st in pp["special_tokens"].values():
            st["ids"] = [remap[int(i)] for i in st.get("ids", [])]
    (out / "tokenizer.json").write_text(json.dumps(tok, indent=2, ensure_ascii=False))

    # tokenizer_config.json: only the added_tokens_decoder ids change (chat_template text stays identical)
    tcfg = _read_json(src / "tokenizer_config.json")
    if tcfg is not None:
        if "added_tokens_decoder" in tcfg:
            tcfg["added_tokens_decoder"] = {str(remap[int(k)]): v for k, v in tcfg["added_tokens_decoder"].items()}
        (out / "tokenizer_config.json").write_text(json.dumps(tcfg, indent=2, ensure_ascii=False) + "\n")

    # slow-tokenizer files, kept consistent with tokenizer.json
    if (src / "vocab.json").exists():
        (out / "vocab.json").write_text(json.dumps(new_vocab, indent=4, ensure_ascii=False))
    if (src / "merges.txt").exists():
        lines = (src / "merges.txt").read_text(encoding="utf-8").split("\n")
        kept_lines = []
        for ln in lines:
            if not ln or ln.startswith("#version"):
                kept_lines.append(ln)
                continue
            a, b = ln.split(" ")
            if a in kept_tokens and b in kept_tokens and a + b in kept_tokens:
                kept_lines.append(ln)
        (out / "merges.txt").write_text("\n".join(kept_lines), encoding="utf-8")

    # configs
    cfg = json.loads((src / "config.json").read_text())
    (out / "config.json").write_text(json.dumps(remap_token_ids(cfg, remap, n_new), indent=2) + "\n")
    gen = _read_json(src / "generation_config.json")
    if gen is not None:   # docs/compliance.md section 8: only eos/pad/bos
        gen = {k: gen[k] for k in ("bos_token_id", "eos_token_id", "pad_token_id") if k in gen}
        (out / "generation_config.json").write_text(json.dumps(remap_token_ids(gen, remap), indent=2) + "\n")
    for name in COPY_VERBATIM:
        if (src / name).exists():
            data = (src / name).read_bytes()
            if name.endswith(".json") and list(_walk_token_ids(json.loads(data))):
                (out / name).write_text(json.dumps(remap_token_ids(json.loads(data), remap), indent=2) + "\n")
            else:
                (out / name).write_bytes(data)

    # weights: slice embedding (and untied lm_head) rows; everything else byte-exact
    files = sorted(p for p in src.glob("*.safetensors"))
    emb = _embedding_tensors(files)
    tied = _tied(cfg)
    if not tied and LM_HEAD not in emb:
        raise ValueError("untied model without lm_head.weight")
    rows = {n: plan.keep for n, (dt, sh) in emb.items() if sh[0] == plan.n_source_rows}
    if not any(n.endswith(EMBED_SUFFIX) for n in rows):
        raise ValueError("no embedding tensor with the planned row count")
    for old in list(out.glob("*.safetensors")) + list(out.glob("model.safetensors.index.json")):
        old.unlink()
    write_sharded(files, out, keep=lambda n: True, row_select=rows)

    remap_doc = {"source": str(src), "source_rows": plan.n_source_rows, "new_vocab_size": n_new,
                 "note": "new token id = index of the source id in `keep`"}
    if plan.rank_merges is not None:
        remap_doc["rank_merges"] = plan.rank_merges
    (out / "vocab_remap.json").write_text(json.dumps({**remap_doc, "keep": plan.keep}) + "\n")
    report = {"source": str(src), "out": str(out), "source_rows": plan.n_source_rows,
              "source_tokens": plan.n_source_tokens, "kept": n_new, "kept_merges": len(merges),
              "source_merges": plan.source_merges, "reasons": plan.reasons, "sliced_tensors": sorted(rows),
              "tied": tied}
    if plan.rank_merges is not None:
        report["rank_merges"] = plan.rank_merges
    if extra_report:
        report.update(extra_report)
    return report


# ------------------------------------------------------------------------------------------------------- corpus
def template_literals(template: str) -> list[str]:
    """String literals of a Jinja template ('...' and "..."), with the escapes Jinja's lexer decodes."""
    out = []
    for m in re.finditer(r"'((?:[^'\\]|\\.)*)'|\"((?:[^\"\\]|\\.)*)\"", template):
        raw = m.group(1) if m.group(1) is not None else m.group(2)
        try:
            out.append(raw.encode("latin-1", "backslashreplace").decode("unicode_escape").encode("latin-1").decode("utf-8"))
        except (UnicodeDecodeError, UnicodeEncodeError):
            out.append(raw)
    return [s for s in out if s]


def _image_split(content: str) -> list[dict]:
    """An SFT content string with `<image>` markers as a content list (the trainer puts the image there)."""
    parts = content.split("<image>")
    items = []
    for i, p in enumerate(parts):
        if i:
            items.append({"type": "image"})
        if p:
            items.append({"type": "text", "text": p})
    return items


def _string_leaves(obj, skip=("image", "images", "id", "group")) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if k in skip:
                continue
            if isinstance(k, str):
                yield k
            yield from _string_leaves(v, skip)
    elif isinstance(obj, list):
        for v in obj:
            yield from _string_leaves(v, skip)
    elif obj is not None and not isinstance(obj, bool):
        yield json.dumps(obj)


def msv_files(root: Path, exclude: Iterable[str] = ()) -> list[Path]:
    """MSV item files under root; `exclude` names top-level sets (folder or file names) left out of the corpus, e.g.
    the unseen-source proxies and every OOD set holding their datasets (ood_v1 ood_v2 v0_unseen unseen_v91
    unseen_v92), so an evaluation on them still sees strings the vocabulary choice never saw."""
    exclude = set(exclude)
    files = set(root.glob("**/items*.jsonl")) | set(root.glob("**/metadata_items*.jsonl")) | set(root.glob("new_v*.jsonl"))
    return sorted(p for p in files if not ({"panel", "work", "devsize"} & set(p.relative_to(root).parts[:-1]))
                  and p.relative_to(root).parts[0] not in exclude)


def prompt_texts() -> Iterator[tuple[str, str]]:
    """The harness replica's and the metadata eval's prompt constants (no item text)."""
    from eval import metadata_eval as me
    from eval.harness_replica import prompts as P
    for name in dir(P):
        v = getattr(P, name)
        if isinstance(v, str) and name.isupper():
            yield "prompts", v
    for kind in P.TaskKind:
        yield "prompts", P.tag_suffix(kind)
        for jc in P.JSON_CONTAINERS:
            yield "prompts", jc.instruction(kind)
    yield "prompts", P.size_line(512, 512)
    for name in ("INSTRUCTION", "RATIONALE_INSTRUCTION", "OFFICIAL_PASS2"):
        yield "prompts", getattr(me, name)
    fields = ["modality", "submodality", "specimen", "body_part", "stain", "medical_domain"]
    yield "prompts", me.OFFICIAL_PASS2.format(fields=me.official_fields({f: "" for f in fields}))
    yield "prompts", me.RATIONALE_INSTRUCTION.format(keys=", ".join(f'"{f}"' for f in fields))


def _containers() -> list[str]:
    from eval.harness_replica import prompts as P
    return ["tags"] + [c.name for c in P.JSON_CONTAINERS]


def _pass1_container() -> str:
    from eval.harness_replica import prompts as P
    return getattr(P, "PASS1_CONTAINER", "final_answer_rationale")


def sft_meta_path(path: Path) -> Path:
    """The line-aligned metadata sidecar of an SFT file (full.jsonl -> full.meta.jsonl): one JSON object per row, with
    the row's dataset_id and sample_id (the stem of the row's first image)."""
    path = Path(path)
    return path.with_name(path.name.removesuffix(".jsonl") + ".meta.jsonl")


def _sft_row_dataset(row: dict, meta_line: str, path: Path, k: int) -> str | None:
    """dataset_id of SFT row k (1-based) from its sidecar line; stops on a sidecar that is shorter or misaligned."""
    if not meta_line.strip():
        raise ValueError(f"{sft_meta_path(path)} ends before row {k} of {path}")
    meta = json.loads(meta_line)
    images, sid = row.get("images") or [], meta.get("sample_id")
    if images and sid is not None and Path(str(images[0])).stem != str(sid):
        raise ValueError(f"{path} row {k}: image {images[0]} is not sample_id {sid} of {sft_meta_path(path)}")
    return meta.get("dataset_id")


def iter_corpus(render: Callable[..., str], template: str, sft_paths: Iterable[Path], msv_root: Path | None,
                max_sft_rows: int | None = None, log: Callable[[str], None] = lambda s: None,
                msv_exclude: Iterable[str] = (), exclude_datasets: Iterable[str] = (),
                excluded: Counter | None = None) -> Iterator[tuple[str, str]]:
    """(source, text) for every unique corpus string. `render(messages, add_generation_prompt, enable_thinking)` renders
    a conversation through the source chat template. `exclude_datasets` leaves every MSV row whose dataset_id is named,
    and every SFT row whose sidecar (sft_meta_path) dataset_id is named, out of the corpus (leave-out tests: their text
    is then unseen by the vocabulary choice); `excluded` counts the rows left out ('msv:<dataset>', 'sft:<dataset>')."""
    seen: set[bytes] = set()
    exclude_ds = set(exclude_datasets)

    def emit(src, s):
        if not s:
            return None
        h = hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=12).digest()
        if h in seen:
            return None
        seen.add(h)
        return src, s

    img = {"type": "image"}
    # chat template: literals and one render per branch
    for s in template_literals(template):
        if (r := emit("chat_template", s)):
            yield r
    tool = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {"type": "object"}}}
    branch_convs = [
        ([{"role": "user", "content": [img, {"type": "text", "text": "Describe."}]}], True, None),
        ([{"role": "user", "content": [img, {"type": "text", "text": "Describe."}]}], True, True),
        ([{"role": "user", "content": [img, {"type": "text", "text": "Describe."}]}], True, False),
        ([{"role": "system", "content": "S."}, {"role": "user", "content": [img, {"type": "text", "text": "Q?"}]},
          {"role": "assistant", "content": "<think>\nr\n</think>\n\nA."}, {"role": "user", "content": "Q2?"}], True, None),
        ([{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Q?"}]}], True, None),
        ([{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "",
          "tool_calls": [{"function": {"name": "f", "arguments": {"x": 1}}}]},
          {"role": "tool", "content": "out"}], True, None, [tool]),
    ]
    for conv, agp, think, *tools in branch_convs:
        if (r := emit("chat_template", render(conv, agp, think, tools[0] if tools else None))):
            yield r
    # prompt templates
    for src, s in prompt_texts():
        if (r := emit(src, s)):
            yield r
    # MSV items and the prompts built from them
    if msv_root is not None:
        from eval import metadata_eval as me
        from eval.harness_replica import prompts as P
        containers, p1 = _containers(), _pass1_container()
        size = P.size_line(512, 512)
        for f in msv_files(msv_root, msv_exclude):
            n0, left_out = len(seen), 0
            for line in open(f):
                row = json.loads(line)
                if exclude_ds and row.get("dataset_id") in exclude_ds:
                    left_out += 1
                    if excluded is not None:
                        excluded[f"msv:{row['dataset_id']}"] += 1
                    continue
                for s in _string_leaves(row):
                    if (r := emit("msv", s)):
                        yield r
                if "metadata_gt" in row:
                    gt = row["metadata_gt"]
                    texts = [me.OFFICIAL_PASS2.format(fields=me.official_fields(gt)), row.get("question", "") +
                             me.INSTRUCTION, row.get("question", "") + me.RATIONALE_INSTRUCTION.format(
                                 keys=", ".join(f'"{k}"' for k in gt))]
                    for t in texts:
                        if (r := emit("msv_prompt", t)):
                            yield r
                    conv = [{"role": "user", "content": [img, {"type": "text", "text": texts[0]}]}]
                    for think in (None, True):
                        if (r := emit("msv_render", render(conv, True, think))):
                            yield r
                elif "question" in row and "task" in row:
                    q, task = row["question"], row["task"]
                    for c in containers:
                        for system in (True, False):
                            msgs = P.build_messages(q, task, container=c, system=system)
                            for t in (msgs[-1]["content"], f"{size}\n{msgs[-1]['content']}"):
                                if (r := emit("msv_prompt", t)):
                                    yield r
                    for c, system, sz in (("tags", True, False), (p1, False, True), (p1, True, False)):
                        msgs = P.build_messages(q, task, container=c, system=system)
                        text = f"{size}\n{msgs[-1]['content']}" if sz else msgs[-1]["content"]
                        msgs[-1]["content"] = [img, {"type": "text", "text": text}]
                        if (r := emit("msv_render", render(msgs, True, None))):
                            yield r
            log(f"msv {f}: {len(seen) - n0} new strings" + (f", {left_out} rows left out" if left_out else ""))
    # SFT rows: every message and the rendered conversation
    for path in sft_paths:
        n0, rows, left_out = len(seen), 0, 0
        with open(path) as fh, (open(sft_meta_path(path)) if exclude_ds else contextlib.nullcontext()) as mh:
            for line in fh:
                if max_sft_rows is not None and rows >= max_sft_rows:
                    break
                rows += 1
                row = json.loads(line)
                if mh is not None:
                    ds = _sft_row_dataset(row, mh.readline(), path, rows)
                    if ds in exclude_ds:
                        left_out += 1
                        if excluded is not None:
                            excluded[f"sft:{ds}"] += 1
                        continue
                conv = []
                for m in row["messages"]:
                    c = m["content"]
                    if isinstance(c, str):
                        for piece in c.split("<image>"):
                            if (r := emit("sft", piece)):
                                yield r
                        conv.append({"role": m["role"], "content": _image_split(c) if "<image>" in c else c})
                    else:
                        conv.append(m)
                if (r := emit("sft_render", render(conv, False, None))):
                    yield r
                if rows % 100000 == 0:
                    log(f"sft {path}: {rows} rows")
            else:
                if mh is not None and mh.readline().strip():
                    raise ValueError(f"{sft_meta_path(path)} has more rows than {path}")
        log(f"sft {path}: {rows} rows, {len(seen) - n0} new strings" + (f", {left_out} rows left out" if left_out else ""))


def make_renderer(tokenizer) -> Callable[..., str]:
    def render(conv, add_generation_prompt=True, enable_thinking=None, tools=None) -> str:
        kw = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
        return tokenizer.apply_chat_template(conv, tokenize=False, add_generation_prompt=add_generation_prompt,
                                             tools=tools, **kw)
    return render


def _batched(it: Iterable, n: int) -> Iterator[list]:
    buf = []
    for x in it:
        buf.append(x)
        if len(buf) >= n:
            yield buf
            buf = []
    if buf:
        yield buf


# --------------------------------------------------------------------------------------------------------- proofs
def prove_corpus(old_tok, new_tok, remap: dict[int, int], corpus: Iterable[tuple[str, str]], batch: int = 20000,
                 log: Callable[[str], None] = print, collect_ids: set[int] | None = None) -> dict:
    """Proofs 1 and 2 over every corpus string with `tokenizers.Tokenizer` objects: remapped source ids equal the new
    ids, and both decode to the same text (which equals the NFC-normalized input)."""
    import unicodedata
    stats = {"strings": 0, "tokens": 0, "encode_mismatch": 0, "decode_mismatch": 0, "roundtrip_not_input": 0,
             "by_source": {}, "examples": []}
    t0 = time.time()
    for chunk in _batched(corpus, batch):
        texts = [s for _, s in chunk]
        old = old_tok.encode_batch(texts, add_special_tokens=False)
        new = new_tok.encode_batch(texts, add_special_tokens=False)
        old_ids = [e.ids for e in old]
        new_ids = [e.ids for e in new]
        old_dec = old_tok.decode_batch(old_ids, skip_special_tokens=False)
        new_dec = new_tok.decode_batch(new_ids, skip_special_tokens=False)
        for (src, s), o, n, od, nd in zip(chunk, old_ids, new_ids, old_dec, new_dec):
            if collect_ids is not None:
                collect_ids.update(o)
            bs = stats["by_source"].setdefault(src, {"strings": 0, "tokens": 0, "mismatch": 0})
            bs["strings"] += 1
            bs["tokens"] += len(o)
            stats["strings"] += 1
            stats["tokens"] += len(o)
            if [remap.get(i, -1) for i in o] != n:
                stats["encode_mismatch"] += 1
                bs["mismatch"] += 1
                if len(stats["examples"]) < 5:
                    stats["examples"].append({"source": src, "text": s[:200]})
            if od != nd:
                stats["decode_mismatch"] += 1
            if nd != unicodedata.normalize("NFC", s):
                stats["roundtrip_not_input"] += 1
        log(f"  proved {stats['strings']} strings / {stats['tokens']} tokens in {time.time() - t0:.0f}s "
            f"(mismatch {stats['encode_mismatch']}, decode {stats['decode_mismatch']})")
    return stats


def prove_vocab(old_tok, new_tok, plan_keep: list[int]) -> dict:
    """Every kept token has the same string and the same decoded text under its new id."""
    bad_str = [o for n, o in enumerate(plan_keep) if old_tok.id_to_token(o) != new_tok.id_to_token(n)]
    old_dec = old_tok.decode_batch([[o] for o in plan_keep], skip_special_tokens=False)
    new_dec = new_tok.decode_batch([[n] for n in range(len(plan_keep))], skip_special_tokens=False)
    bad_dec = [o for o, a, b in zip(plan_keep, old_dec, new_dec) if a != b]
    return {"kept_ids_checked": len(plan_keep), "token_string_mismatch": len(bad_str), "decode_mismatch": len(bad_dec),
            "new_vocab_size": new_tok.get_vocab_size(with_added_tokens=True)}


def prove_hf(src: Path, out: Path, remap: dict[int, int], texts: list[str], image_path: str | None) -> dict:
    """Proofs at the transformers level (what vLLM loads): AutoTokenizer encodings, special ids, the chat template
    (byte-identical, same rendered text, remapped ids, image placeholders) and the processor on a real image."""
    from transformers import AutoProcessor, AutoTokenizer

    res: dict = {}
    old = AutoTokenizer.from_pretrained(str(src))
    new = AutoTokenizer.from_pretrained(str(out))
    res["len_old"], res["len_new"] = len(old), len(new)
    mism = 0
    for s in texts:
        if [remap[i] for i in old(s, add_special_tokens=False)["input_ids"]] != new(s, add_special_tokens=False)["input_ids"]:
            mism += 1
    res["autotokenizer_strings"], res["autotokenizer_mismatch"] = len(texts), mism
    specials = {}
    for attr in ("eos_token_id", "pad_token_id", "bos_token_id", "unk_token_id"):
        a, b = getattr(old, attr, None), getattr(new, attr, None)
        specials[attr] = {"old": a, "new": b, "ok": (a is None and b is None) or (a is not None and remap.get(a) == b)}
    for t in ("<|image_pad|>", "<|video_pad|>", "<|vision_start|>", "<|vision_end|>", "<|im_start|>", "<|im_end|>",
              "<think>", "</think>", "<|endoftext|>"):
        a, b = old.convert_tokens_to_ids(t), new.convert_tokens_to_ids(t)
        specials[t] = {"old": a, "new": b, "ok": remap.get(a) == b}
    res["special_ids"] = specials
    cfg_old = json.loads((src / "config.json").read_text())
    cfg_new = json.loads((out / "config.json").read_text())
    res["config_ids"] = {p: {"old": i, "new": j, "ok": remap.get(i) == j}
                         for (p, i), (_, j) in zip(_walk_token_ids(cfg_old), _walk_token_ids(cfg_new))}
    # chat template
    t_old = (src / "chat_template.jinja").read_bytes()
    t_new = (out / "chat_template.jinja").read_bytes()
    tc_old = json.loads((src / "tokenizer_config.json").read_text()).get("chat_template")
    tc_new = json.loads((out / "tokenizer_config.json").read_text()).get("chat_template")
    res["chat_template_byte_identical"] = t_old == t_new and tc_old == tc_new
    img = {"type": "image"}
    convs = [
        [{"role": "user", "content": [img, {"type": "text", "text": "What is shown?"}]}],
        [{"role": "system", "content": "You are a medical vision-language assistant evaluating biomedical images."},
         {"role": "user", "content": [img, {"type": "text", "text": "Classify the lesion."}]}],
        [{"role": "user", "content": [img, {"type": "text", "text": "a"}]}, {"role": "assistant", "content": "b"},
         {"role": "user", "content": "c"}],
    ]
    tmpl_ok = 0
    tmpl_n = 0
    img_pos_ok = 0
    old_img, new_img = old.convert_tokens_to_ids("<|image_pad|>"), new.convert_tokens_to_ids("<|image_pad|>")
    for conv in convs:
        for think in (None, True, False):
            kw = {} if think is None else {"enable_thinking": think}
            a = old.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, **kw)
            b = new.apply_chat_template(conv, tokenize=False, add_generation_prompt=True, **kw)
            ia = old(a, add_special_tokens=False)["input_ids"]
            ib = new(b, add_special_tokens=False)["input_ids"]
            tmpl_n += 1
            tmpl_ok += a == b and [remap[i] for i in ia] == ib
            img_pos_ok += [k for k, i in enumerate(ia) if i == old_img] == [k for k, i in enumerate(ib) if i == new_img]
    res["chat_template_renders"] = {"n": tmpl_n, "identical_text_and_remapped_ids": tmpl_ok,
                                    "image_placeholder_positions_ok": img_pos_ok}
    if image_path:
        from PIL import Image
        po = AutoProcessor.from_pretrained(str(src))
        pn = AutoProcessor.from_pretrained(str(out))
        im = Image.open(image_path).convert("RGB")
        conv = [{"role": "user", "content": [img, {"type": "text", "text": "Which diagnosis fits this image?"}]}]
        text = po.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        text_n = pn.apply_chat_template(conv, tokenize=False, add_generation_prompt=True)
        bo = po(text=[text], images=[im], return_tensors="np")
        bn = pn(text=[text_n], images=[im], return_tensors="np")
        ids_o, ids_n = bo["input_ids"][0].tolist(), bn["input_ids"][0].tolist()
        res["processor"] = {
            "image": image_path, "text_identical": text == text_n, "n_input_ids": len(ids_o),
            "image_pad_count_old": ids_o.count(old_img), "image_pad_count_new": ids_n.count(new_img),
            "input_ids_remapped_equal": [remap[i] for i in ids_o] == ids_n,
            "pixel_values_equal": bool((bo["pixel_values"] == bn["pixel_values"]).all()),
            "image_grid_thw_equal": bool((bo["image_grid_thw"] == bn["image_grid_thw"]).all()),
            "processor_image_token_id": {"old": getattr(po, "image_token_id", None),
                                         "new": getattr(pn, "image_token_id", None)}}
    return res


def prove_closure(old_tok_json: dict, new_tok_json: dict, rank_merges: int | None = None) -> dict:
    """Proof 5, the trimmed BPE's structure: the kept base tokens are closed under the merge-parent relation (both
    parents of every source merge that produces a kept token are kept), every kept token that a source merge produces
    is produced by a kept merge (no unreachable row), the kept merges are exactly the source merges over kept tokens
    in source order (relative ranks unchanged) and, for the rank-prefix margin, the trimmed merge list starts with
    the source's first N merges."""
    old_merges = [split_merge(m) for m in old_tok_json["model"]["merges"]]
    new_merges = [split_merge(m) for m in new_tok_json["model"]["merges"]]
    kept = set(new_tok_json["model"]["vocab"])
    by_result = merges_by_result(old_merges)
    open_parents = sorted({p for t in kept for pair in by_result.get(t, ()) for p in pair if p not in kept})
    produced = {a + b for a, b in new_merges}
    unproduced = sorted(t for t in kept if t in by_result and t not in produced)
    expected = [m for m in old_merges if m[0] in kept and m[1] in kept and m[0] + m[1] in kept]
    res = {"kept_base_tokens": len(kept), "kept_merges": len(new_merges), "open_parents": len(open_parents),
           "unproduced_merged_tokens": len(unproduced), "merges_equal_filtered_source_order": new_merges == expected,
           "examples": (open_parents + unproduced)[:5]}
    if rank_merges is not None:
        res["rank_merges"] = rank_merges
        res["rank_prefix_intact"] = new_merges[:rank_merges] == old_merges[:rank_merges]
    res["ok"] = bool(not open_parents and not unproduced and res["merges_equal_filtered_source_order"]
                     and res.get("rank_prefix_intact", True))
    return res


def prove_params(src: Path, out: Path) -> dict:
    """Parameter counts before and after the trim. A dense model uses every parameter (active = total; a tied embedding
    is stored and counted once); a mixture-of-experts model counts its routed experts at top_k / num_experts
    (package.param_count). The trim removes embedding rows (and an untied lm_head's) only, so total and active drop by
    the same amount and the routed experts are untouched (ok). The Track-3 multiplier uses the active count; an MoE also
    reports the total-basis multiplier."""
    from package.param_count import census
    a, b = census(src), census(out)

    def side(c: dict) -> dict:
        d = {"total": c["total"], "active": c["active"], "by_component": c["by_component"],
             "track3_multiplier": round(track3_multiplier(c["active"]), 5)}
        if c.get("moe"):
            d["moe"] = {k: c["moe"][k] for k in ("num_experts", "top_k", "routed", "routed_inactive", "problems")}
            d["track3_multiplier_total_basis"] = round(track3_multiplier(c["total"]), 5)
        return d
    res = {"source": side(a), "trimmed": side(b), "removed": a["total"] - b["total"],
           "multiplier_gain": round(track3_multiplier(b["active"]) / track3_multiplier(a["active"]) - 1, 5)}
    same_moe = (bool(a.get("moe")) == bool(b.get("moe")) and (not a.get("moe") or (
        all(a["moe"][k] == b["moe"][k] for k in ("num_experts", "top_k", "routed", "routed_inactive"))
        and not a["moe"]["problems"] and not b["moe"]["problems"])))
    if a.get("moe") or b.get("moe"):
        res["removed_active"] = a["active"] - b["active"]
    res["ok"] = bool(same_moe and a["total"] - b["total"] == a["active"] - b["active"])
    return res


def _first_msv_image(msv_root: Path) -> str | None:
    for f in msv_files(msv_root):
        for line in open(f):
            p = json.loads(line).get("image")
            if p and Path(p).exists():
                return p
    return None


# --------------------------------------------------------------------------------------------------- commands
def _log(msg: str):
    print(f"[trim_vocab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def file_record(p: Path) -> dict:
    """{"path", "sha256", "bytes", "lines"} of a file, read once."""
    h, size, lines = hashlib.sha256(), 0, 0
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
            size += len(b)
            lines += b.count(b"\n")
    return {"path": str(Path(p).resolve()), "sha256": h.hexdigest(), "bytes": size, "lines": lines}


def read_keep_list(p: Path) -> tuple[list[int], dict]:
    """The ids of a keep list (a JSON list of different whole numbers) and its file_record with the number of ids."""
    ids = json.loads(Path(p).read_text())
    if not isinstance(ids, list) or not ids or any(not isinstance(i, int) or isinstance(i, bool) or i < 0 for i in ids) \
            or len(set(ids)) != len(ids):
        raise ValueError(f"{p} is not a JSON list of different token ids")
    rec = file_record(p)
    return ids, {"path": rec["path"], "sha256": rec["sha256"], "ids": len(ids)}


def _corpus_for(src: Path, args) -> tuple[Callable, str]:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(src))
    template = (src / "chat_template.jinja").read_text()
    return make_renderer(tok), template


def cmd_build(args) -> dict:
    from tokenizers import Tokenizer

    from data_engine.guard import assert_not_quarantined

    src, out = Path(args.src), Path(args.out)
    for p in [src, out, *args.sft, args.msv]:
        assert_not_quarantined(str(p))
    render, template = _corpus_for(src, args)
    old_tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    tok_json = json.loads((src / "tokenizer.json").read_text())
    added = added_tokens(src)
    n_rows = embedding_rows(src)
    _log(f"source: {len(tok_json['model']['vocab'])} base + {len(added)} added tokens, {n_rows} embedding rows")

    corpus_ids: set[int] = set()
    by_source: dict[str, list[int]] = {}
    t0 = time.time()
    excluded: Counter = Counter()
    corpus = iter_corpus(render, template, args.sft, args.msv, args.max_sft_rows, _log, args.msv_exclude,
                         args.exclude_datasets, excluded)
    for chunk in _batched(corpus, 20000):
        encs = old_tok.encode_batch([s for _, s in chunk], add_special_tokens=False)
        for (srcname, s), e in zip(chunk, encs):
            corpus_ids.update(e.ids)
            st = by_source.setdefault(srcname, [0, 0])
            st[0] += 1
            st[1] += len(e.ids)
    _log(f"corpus: {sum(v[0] for v in by_source.values())} strings, {len(corpus_ids)} distinct tokens "
         f"({time.time() - t0:.0f}s)")
    left_out = {kind: {d: excluded[f"{kind}:{d}"] for d in sorted(args.exclude_datasets)} for kind in ("sft", "msv")}
    if args.exclude_datasets:
        unmatched = sorted(d for d in args.exclude_datasets if not left_out["sft"][d] and not left_out["msv"][d])
        if unmatched:
            raise ValueError(f"--exclude-datasets names datasets without any corpus row: {unmatched}")
        _log(f"left out {sum(left_out['sft'].values())} sft rows and {sum(left_out['msv'].values())} msv rows of "
             f"{len(args.exclude_datasets)} datasets")
    refs = referenced_ids(src)
    margin = {"full": MARGIN_RANGES, "ascii": ASCII_ONLY_RANGES, "none": (), "rank": (), "list": ()}[args.margin]
    keep_record = None
    if args.margin == "rank" and args.rank_merges is not None:
        plan = plan_keep(tok_json, added, n_rows, corpus_ids, refs.values(), (), rank_merges=args.rank_merges)
    elif args.margin == "rank":
        plan = plan_for_rows(tok_json, added, n_rows, corpus_ids, refs.values(), args.rank_rows)
        _log(f"rank margin: N = {plan.rank_merges} merges keeps {len(plan.keep)} rows (<= {args.rank_rows})")
    elif args.margin == "list":
        ids, keep_record = read_keep_list(args.keep_list)
        plan = plan_keep(tok_json, added, n_rows, corpus_ids, refs.values(), (), keep_list=ids)
        keep_record["rows_beyond_the_list"] = len(set(plan.keep) - set(ids))
        _log(f"list margin: {len(ids)} ids of {args.keep_list}, {keep_record['rows_beyond_the_list']} more rows for our own texts")
    else:
        plan = plan_keep(tok_json, added, n_rows, corpus_ids, refs.values(), margin)
    # what the other margin choices would keep (reported only, so the trade-off is visible)
    alternatives = {}
    for name, rng in (("full", MARGIN_RANGES), ("ascii", ASCII_ONLY_RANGES), ("none", ())):
        alt = plan if name == args.margin else plan_keep(tok_json, added, n_rows, corpus_ids, refs.values(), rng)
        alternatives[name] = len(alt.keep)
    if args.margin in ("rank", "list"):
        alternatives[args.margin] = len(plan.keep)
    _log(f"plan: keep {len(plan.keep)} of {n_rows} rows; reasons {plan.reasons}; alternatives {alternatives}")
    report = write_trimmed(src, out, plan, extra_report={
        "margin": args.margin, "margin_ranges": [f"U+{lo:04X}-U+{hi:04X} {n}" for lo, hi, n in margin],
        "rank_rows": args.rank_rows, "keep_list": keep_record,
        "corpus": {"by_source": {k: {"strings": v[0], "tokens": v[1]} for k, v in by_source.items()},
                   "distinct_tokens": len(corpus_ids), "sft": [str(p) for p in args.sft], "sft_files": [file_record(p) for p in args.sft],
                   "max_sft_rows": args.max_sft_rows, "msv_files": [str(p) for p in msv_files(args.msv, args.msv_exclude)],
                   "msv_exclude": list(args.msv_exclude), "exclude_datasets": sorted(args.exclude_datasets),
                   "excluded_rows": left_out},
        "kept_if_margin": alternatives, "referenced": refs})
    _log(f"wrote {out}")
    if not args.no_verify:
        report["proofs"] = cmd_verify(args, plan_keep_ids=plan.keep, render_template=(render, template))
    (out / "trim_report.json").write_text(json.dumps(report, indent=2) + "\n")
    report["export_verify"] = _export_report(out, getattr(args, "moe_answers", None))
    return report


def _export_report(out: Path, moe_answers: str | None = None) -> dict:
    """package.export.verify of the trimmed copy at Track 3 (a mixture-of-experts model over 12B total only with
    moe_answers, the citation of the organizers' written answers to Q1, Q2 and Q3)."""
    from package.export import verify as export_verify
    rep = export_verify(out, track=3, moe_answers=moe_answers)
    (out / "export_report.json").write_text(json.dumps(rep, indent=2) + "\n")
    _log(f"export verify: ok={rep['ok']} problems={rep['problems']}")
    return {"ok": rep["ok"], "problems": rep["problems"]}


def cmd_verify(args, plan_keep_ids: list[int] | None = None, render_template=None) -> dict:
    from tokenizers import Tokenizer

    src, out = Path(args.src), Path(args.out)
    keep = plan_keep_ids or json.loads((out / "vocab_remap.json").read_text())["keep"]
    remap = {o: n for n, o in enumerate(keep)}
    render, template = render_template or _corpus_for(src, args)
    old_tok = Tokenizer.from_file(str(src / "tokenizer.json"))
    new_tok = Tokenizer.from_file(str(out / "tokenizer.json"))
    proofs: dict = {}
    _log("proof 1+2: corpus encodings and decodings")
    hf_texts: list[tuple[str, str]] = []

    def tee():
        sft = 0
        for src_name, s in iter_corpus(render, template, args.sft, args.msv, args.max_sft_rows, _log,
                                       args.msv_exclude, args.exclude_datasets):
            if not src_name.startswith("sft") or sft < 20000:
                sft += src_name.startswith("sft")
                hf_texts.append((src_name, s))
            yield src_name, s

    proofs["corpus"] = prove_corpus(old_tok, new_tok, remap, tee(), log=_log)
    proofs["vocab"] = prove_vocab(old_tok, new_tok, keep)
    _log(f"vocab: {proofs['vocab']}")
    _log("proof 3: transformers tokenizer, chat template, processor")
    proofs["hf"] = prove_hf(src, out, remap, [s for _, s in hf_texts], _first_msv_image(args.msv))
    _log(f"hf: strings {proofs['hf']['autotokenizer_strings']} mismatch {proofs['hf']['autotokenizer_mismatch']}; "
         f"template {proofs['hf']['chat_template_renders']}; processor {proofs['hf'].get('processor')}")
    proofs["params"] = prove_params(src, out)
    _log(f"params: {proofs['params']}")
    rank_merges = json.loads((out / "vocab_remap.json").read_text()).get("rank_merges")
    proofs["closure"] = prove_closure(json.loads((src / "tokenizer.json").read_text()),
                                      json.loads((out / "tokenizer.json").read_text()), rank_merges)
    _log(f"closure: {proofs['closure']}")
    c, v, h = proofs["corpus"], proofs["vocab"], proofs["hf"]
    # tokens listed only in tokenizer_config.json (Qwen3.5's audio tokens) are added by transformers, not tokenizers
    in_tok_json = len(json.loads((out / "tokenizer.json").read_text())["model"]["vocab"]) + len(
        json.loads((out / "tokenizer.json").read_text())["added_tokens"])
    proofs["ok"] = bool(
        c["encode_mismatch"] == 0 and c["decode_mismatch"] == 0 and v["token_string_mismatch"] == 0
        and v["decode_mismatch"] == 0 and v["new_vocab_size"] == in_tok_json and h["autotokenizer_mismatch"] == 0
        and h["len_new"] == len(keep) and all(x["ok"] for x in h["special_ids"].values())
        and all(x["ok"] for x in h["config_ids"].values()) and h["chat_template_byte_identical"]
        and h["chat_template_renders"]["identical_text_and_remapped_ids"] == h["chat_template_renders"]["n"]
        and h["chat_template_renders"]["image_placeholder_positions_ok"] == h["chat_template_renders"]["n"]
        and (not h.get("processor") or (h["processor"]["input_ids_remapped_equal"] and h["processor"]["pixel_values_equal"]
                                        and h["processor"]["text_identical"]))
        and proofs["closure"]["ok"] and proofs["params"]["ok"])
    if plan_keep_ids is None:
        (out / "trim_proofs.json").write_text(json.dumps(proofs, indent=2) + "\n")
    _log(f"proofs ok={proofs['ok']}")
    return proofs


def compare_predictions(a_path: Path, b_path: Path, keep: list[int] | None = None) -> dict:
    """Proof 6: greedy predictions of the source (a) and trimmed (b) model, item by item."""
    a = {json.loads(l)["id"]: json.loads(l) for l in open(a_path)}
    b = {json.loads(l)["id"]: json.loads(l) for l in open(b_path)}
    common = sorted(set(a) & set(b))
    diff = [i for i in common if a[i]["raw"] != b[i]["raw"]]
    out = {"a": str(a_path), "b": str(b_path), "n_a": len(a), "n_b": len(b), "compared": len(common),
           "identical": len(common) - len(diff), "different": len(diff), "missing_in_b": len(set(a) - set(b)),
           "examples": []}
    for i in diff[:10]:
        ra, rb = a[i]["raw"], b[i]["raw"]
        k = next((j for j in range(min(len(ra), len(rb))) if ra[j] != rb[j]), min(len(ra), len(rb)))
        out["examples"].append({"id": i, "first_diff_char": k, "a": ra[max(0, k - 40):k + 60],
                                "b": rb[max(0, k - 40):k + 60]})
    return out


def cmd_compare(args) -> dict:
    res = compare_predictions(Path(args.a), Path(args.b))
    print(json.dumps(res, indent=2))
    return res


GREEDY_PROTOCOLS = ("legacy", "official")


def greedy_requests(rows: list[dict], pass_: int, protocol: str = "legacy") -> tuple[list, dict]:
    """Chat requests and engine/decoding limits for proof 6.

    legacy (the rc0 identity runs): eval.harness_replica.run_vllm's Pass 1 (tags container + system prompt, pad_to_512,
    2,048 new tokens, max_model_len 16,384) and eval.metadata_eval run --instruction official's Pass 2 (fields in the
    item's own order, pad_to_512, 512 new tokens, max_model_len 8,192).
    official: exactly what the official-protocol replica sends (eval.harness_replica.run_official, package.dry_run):
    prompts.pass1_messages / prompts.pass2_messages(run_official.ordered_fields(...)), the ORIGINAL image (RGB only),
    max_new_tokens 4,096 and max_model_len 16,384 as in mmbu_eval.yaml, enable_thinking false."""
    from eval.harness_replica.run_official import load_image, ordered_fields
    if protocol not in GREEDY_PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r} (choose from {GREEDY_PROTOCOLS})")

    def with_image(msgs: list[dict], img) -> list[dict]:
        msgs[-1]["content"] = [{"type": "image_pil", "image_pil": img}, {"type": "text", "text": msgs[-1]["content"]}]
        return msgs

    if protocol == "official":
        from eval.harness_replica.prompts import pass1_messages, pass2_messages
        convs = [with_image(pass1_messages(r["question"], r["task"]) if pass_ == 1 else
                            pass2_messages(ordered_fields(r["metadata_gt"])), load_image(r["image"])) for r in rows]
        return convs, {"max_model_len": 16384, "max_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}}

    from PIL import Image

    from data_engine.guard import assert_not_quarantined
    from eval import metadata_eval as me
    from eval.harness_replica.images import pad_to_512, to_rgb_like_qwen_vl_utils
    from eval.harness_replica.prompts import build_messages
    convs = []
    for r in rows:
        assert_not_quarantined(r["image"])
        img = to_rgb_like_qwen_vl_utils(pad_to_512(Image.open(r["image"])))
        if pass_ == 1:
            msgs = build_messages(r["question"], r["task"], container="tags", system=True)
        else:
            msgs = [{"role": "user", "content": me.OFFICIAL_PASS2.format(fields=me.official_fields(r["metadata_gt"]))}]
        convs.append(with_image(msgs, img))
    spec = (16384, 2048) if pass_ == 1 else (8192, 512)
    return convs, {"max_model_len": spec[0], "max_tokens": spec[1], "chat_template_kwargs": None}


def greedy_engine_extra(protocol: str, gdn_prefill_backend: str | None) -> dict:
    """Engine arguments beyond the shared ones. legacy keeps the envs/train workaround (triton GDN prefill, progress.md
    2026-11-26); official uses vLLM's default kernel, as the mmbu_eval.yaml settings do. A named backend overrides
    either; "default" means no override."""
    backend = gdn_prefill_backend or ("triton" if protocol == "legacy" else "default")
    return {} if backend == "default" else {"gdn_prefill_backend": backend}


def cmd_greedy(args) -> int:
    """Deterministic greedy runs for proof 6: one request at a time (max_num_seqs=1), so batch composition (which
    makes batched vLLM runs differ from themselves) cannot change the numerics. Requests per greedy_requests
    (--protocol legacy reproduces the rc0 runs; official mirrors the organizers' protocol). Records token ids (mapped
    to source ids with --remap) and the top-k logprobs of every step."""
    from vllm import LLM, SamplingParams

    from eval.gpu_mem import fit_gpu_mem

    rows = [json.loads(l) for l in open(args.items)]
    back = None
    if args.remap:
        back = json.loads(Path(args.remap).read_text())["keep"]          # new id -> source id
    convs, spec = greedy_requests(rows, args.pass_, args.protocol)
    llm = LLM(model=args.model, dtype="bfloat16", max_model_len=spec["max_model_len"],
              gpu_memory_utilization=fit_gpu_mem(0.5), limit_mm_per_prompt={"image": 1}, max_num_seqs=1, seed=0,
              **greedy_engine_extra(args.protocol, args.gdn_prefill_backend))
    chat_kw = {"chat_template_kwargs": spec["chat_template_kwargs"]} if spec["chat_template_kwargs"] else {}
    outs = llm.chat(convs, SamplingParams(temperature=0.0, max_tokens=spec["max_tokens"], logprobs=args.logprobs),
                    **chat_kw)

    def src(i: int) -> int:
        return back[i] if back is not None else i

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        for r, o in zip(rows, outs):
            c = o.outputs[0]
            top = [[[src(t), round(lp.logprob, 6)] for t, lp in sorted(step.items(), key=lambda kv: kv[1].rank)]
                   for step in (c.logprobs or [])]
            f.write(json.dumps({"id": r["id"], "raw": c.text, "ids": [src(t) for t in c.token_ids], "top": top,
                                "truncated": c.finish_reason == "length"}) + "\n")
    print(f"wrote {len(rows)} greedy runs to {args.out}")
    return 0


def compare_tokens(a_path: Path, b_path: Path, keep: list[int] | None = None) -> dict:
    """Token-level proof 6 on two `greedy` outputs in source-id space: identical sequences, or for each divergence the
    step, both tokens, whether the source argmax was a removed token, and the source model's top-1/top-2 margin."""
    a = {json.loads(l)["id"]: json.loads(l) for l in open(a_path)}
    b = {json.loads(l)["id"]: json.loads(l) for l in open(b_path)}
    keep_set = set(keep) if keep is not None else None
    common = sorted(set(a) & set(b))
    out = {"compared": len(common), "identical_ids": 0, "identical_text": 0, "diverged": [], "removed_argmax_steps": 0}
    for i in common:
        x, y = a[i], b[i]
        out["identical_text"] += x["raw"] == y["raw"]
        if keep_set is not None:
            out["removed_argmax_steps"] += sum(1 for t in x["ids"] if t not in keep_set)
        if x["ids"] == y["ids"]:
            out["identical_ids"] += 1
            continue
        k = next((j for j in range(min(len(x["ids"]), len(y["ids"]))) if x["ids"][j] != y["ids"][j]),
                 min(len(x["ids"]), len(y["ids"])))
        d = {"id": i, "step": k, "a_token": x["ids"][k] if k < len(x["ids"]) else None,
             "b_token": y["ids"][k] if k < len(y["ids"]) else None}
        if keep_set is not None and d["a_token"] is not None:
            d["a_token_removed"] = d["a_token"] not in keep_set
        for name, r in (("a", x), ("b", y)):
            if k < len(r["top"]) and len(r["top"][k]) >= 2:
                d[f"{name}_top2"] = r["top"][k][:2]
                d[f"{name}_margin"] = round(r["top"][k][0][1] - r["top"][k][1][1], 6)
        out["diverged"].append(d)
    out["n_diverged"] = len(out["diverged"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("build", "verify"):
        p = sub.add_parser(name)
        p.add_argument("--src", required=True, type=Path, help="source HF export dir")
        p.add_argument("--out", required=True, type=Path, help="trimmed export dir")
        p.add_argument("--sft", nargs="*", type=Path, default=list(SFT_DEFAULT))
        p.add_argument("--msv", type=Path, default=MSV_DEFAULT)
        p.add_argument("--max-sft-rows", type=int, default=None, help="per SFT file (quick runs)")
        p.add_argument("--msv-exclude", nargs="*", default=[],
                       help="top-level MSV sets (folder or file names) left out of the corpus: the unseen-source "
                            "proxies and every OOD set holding their datasets, e.g. ood_v1 ood_v2 v0_unseen "
                            "unseen_v91 unseen_v92")
        p.add_argument("--exclude-datasets", nargs="*", default=[],
                       help="dataset_ids whose rows are left out of the corpus: every MSV row with that dataset_id and "
                            "every SFT row whose sidecar <file>.meta.jsonl names it (leave-out tests)")
        if name == "build":
            p.add_argument("--margin", choices=["full", "ascii", "none", "rank", "list"], default="full",
                           help="safety margin: full = MARGIN_RANGES (default), ascii = printable ASCII only, "
                                "rank = the results of the first N merges by BPE rank, list = the ids of --keep-list")
            p.add_argument("--keep-list", type=Path, default=None, help="list margin: a JSON list of source token ids")
            p.add_argument("--rank-merges", type=int, default=None, help="rank margin: N")
            p.add_argument("--rank-rows", type=int, default=None,
                           help="rank margin: the largest N whose plan keeps at most this many rows")
            p.add_argument("--no-verify", action="store_true")
            p.add_argument("--moe-over-12b-answers", dest="moe_answers", default=None, metavar="CITATION",
                           help="mixture-of-experts model over the brief's 12B total cap (the unpruned X_U): the "
                                "trimmed copy's Track-3 export verify passes only with a citation of the organizers' "
                                "written answers to Q1, Q2 and Q3, e.g. 'docs/office_hours_log.md:31 (Q1, Q2, Q3)'")
    c = sub.add_parser("compare")
    c.add_argument("--a", required=True, help="source-model predictions (jsonl with id, raw)")
    c.add_argument("--b", required=True, help="trimmed-model predictions")
    c.add_argument("--tokens", action="store_true", help="token-level comparison of two `greedy` outputs")
    c.add_argument("--remap", default=None, help="vocab_remap.json (flags source argmax tokens that were removed)")
    g = sub.add_parser("greedy")
    g.add_argument("--model", required=True)
    g.add_argument("--items", required=True)
    g.add_argument("--out", required=True)
    g.add_argument("--pass", dest="pass_", type=int, choices=[1, 2], required=True)
    g.add_argument("--remap", default=None, help="vocab_remap.json of a trimmed model: record source ids")
    g.add_argument("--logprobs", type=int, default=5)
    g.add_argument("--protocol", choices=GREEDY_PROTOCOLS, default="legacy",
                   help="legacy = the rc0 identity runs; official = the organizers' protocol (run_official requests)")
    g.add_argument("--gdn-prefill-backend", choices=["triton", "flashinfer", "cutedsl", "default"], default=None,
                   help="default per protocol: legacy triton (envs/train workaround), official vLLM's own")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        if args.margin == "rank" and (args.rank_merges is None) == (args.rank_rows is None):
            ap.error("--margin rank needs exactly one of --rank-merges, --rank-rows")
        if args.margin != "rank" and (args.rank_merges is not None or args.rank_rows is not None):
            ap.error("--rank-merges and --rank-rows apply to --margin rank only")
        if (args.margin == "list") != (args.keep_list is not None):
            ap.error("--keep-list belongs to --margin list, which needs it")
    if args.cmd == "greedy":
        return cmd_greedy(args)
    if args.cmd == "compare" and args.tokens:
        keep = json.loads(Path(args.remap).read_text())["keep"] if args.remap else None
        res = compare_tokens(Path(args.a), Path(args.b), keep)
        print(json.dumps(res, indent=2))
        return 0 if res["n_diverged"] == 0 else 1
    if args.cmd == "build":
        rep = cmd_build(args)
        ok = rep.get("proofs", {}).get("ok", True)
        print(json.dumps({k: rep[k] for k in ("kept", "source_rows", "reasons", "kept_if_margin")}, indent=2))
        if "proofs" in rep:
            print(json.dumps(rep["proofs"]["params"], indent=2))
        print(json.dumps({"export_verify": rep["export_verify"]}, indent=2))   # Track-3 limits of the trimmed copy
        return 0 if ok else 1
    if args.cmd == "verify":
        return 0 if cmd_verify(args)["ok"] else 1
    res = cmd_compare(args)
    return 0 if res["different"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
