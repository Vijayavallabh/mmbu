"""Validate a submission folder against the MMBU Submission Guide (and our packaging rules, docs/compliance.md 8).

Checks (errors fail validation; warnings are printed for a human decision):
- required root files: mmbu_eval.yaml, MMBU_EVAL.md, config.json, weights, tokenizer, processor, chat template;
- mmbu_eval.yaml: only the Guide's keys (anything else fails), every key present, types and allowed values
  (max_new_tokens <= 4096, dtype bfloat16|float16, runner vllm|transformers, ...), cross-field rules;
- no .bin/.pt/.pth/.ckpt/.pkl (or other pickle) files anywhere; weights are .safetensors only, index consistent;
- precision: every tensor BF16/FP16; no quantization config. FP32 tensors that the stock Qwen3.5 checkpoints also
  keep in FP32 (linear_attn.A_log, linear_attn.norm.weight) are allowed (organizer e-mail reply relayed by the user on
  2026-12-04: "BF16 or FP16" means the bulk of the weights) and are counted in stock_fp32_tensors; they become
  errors only with --strict-precision;
- tokenizer/processor/template present for offline use; token ids in config and generation_config inside the vocab;
  generation_config holds only bos/eos/pad;
- the largest image against max_model_len (image_budget): for a vision model, the folder's own preprocessor_config.json
  (and the yaml's mm_processor_kwargs) bound an image to max_pixels // (patch_size x merge_size)^2 visual tokens, and
  max_model_len must hold that many plus REPLY_TOKENS (4,096: the Guide's new tokens) plus PROMPT_MARGIN (1,024: chat
  template, vision start/end tokens and question text), since input plus output must fit the context (organizer
  ruling relayed on 2026-12-10, docs/office_hours_log.md); a processor config that states no such bound is an error;
- MMBU_EVAL.md has the Guide's sections; placeholders are warnings, errors with --final;
- parameter counts (total/active), an untied model's lm_head, the Track 3 limit and multiplier (track 3 only), and the
  Guide's 27B-active line above which a model is evaluated through an API (warning). Active = total for a dense model;
  a mixture-of-experts (MoE) model counts its routed experts at top_k / num_experts (package.param_count, from
  config.json, with the expert counts checked against the tensors). Track 3 limits: dense total < 4.0e9; MoE active
  <= 4e9 and total <= 12e9 (brief), an MoE over 12B total only with --moe-over-12b-answers citing the organizers'
  written answers to Q1, Q2 and Q3 (MoE addendum U2); the multiplier uses active parameters, and the total-basis
  multiplier is reported next to it; every Track-3 MoE gets a warning that designation needs the written answers;
- our release rules (MMBU_PLAN.md 12.4b item 8, docs/compliance.md sections 5 and 10): README.md model card with front
  matter (license, base_model, pipeline_tag, language), LICENSE = the CC BY-NC-SA 4.0 legal code when the card declares
  that licence (another licence is a warning), the base model's licence text as LICENSE.base-model; card placeholders
  (team name) are warnings, errors with --final;
- no private references in any text file of the folder a reader sees (README.md, TRAINING_DATA.md, MMBU_EVAL.md,
  mmbu_eval.yaml, configuration and template files): tokens, local paths, links to private Hugging Face repos
  (package.model_card.private_references, an offline check against the known private repos and our own namespaces).

  uv run python -m package.validate_submission <submission_dir> [--final] [--strict-precision]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ALLOWED_KEYS = ("team_name", "track", "dtype", "runner", "transformers_version", "max_model_len", "trust_remote_code",
                "model_impl", "chat_template", "enable_thinking", "max_new_tokens", "mm_processor_kwargs",
                "limit_mm_per_prompt", "tensor_parallel_size")
FORBIDDEN_SUFFIXES = (".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle")
STOCK_FP32_SUFFIXES = ("linear_attn.A_log", "linear_attn.norm.weight")    # FP32 in stock Qwen/Qwen3.5-* checkpoints
PLACEHOLDER = re.compile(r"TODO|PLACEHOLDER|TBD|FILL[ _-]?IN", re.IGNORECASE)
MD_SECTIONS = {
    "architecture": re.compile(r"^#+ .*architecture", re.IGNORECASE | re.MULTILINE),
    "runner": re.compile(r"^#+ .*(runner|version)", re.IGNORECASE | re.MULTILINE),
    "processor_template": re.compile(r"^#+ .*(processor|chat template)", re.IGNORECASE | re.MULTILINE),
    "known_issues": re.compile(r"^#+ .*known issues", re.IGNORECASE | re.MULTILINE),
    "resources": re.compile(r"^#+ .*(gpu memory|seconds per question|resources)", re.IGNORECASE | re.MULTILINE),
    "dev_examples": re.compile(r"^#+ .*(dev-set|dev set).*example", re.IGNORECASE | re.MULTILINE),
}
TRACK3_LIMIT = 4_000_000_000
TRACK3_P_REF = 4.66e9
API_ACTIVE_LIMIT = 27_000_000_000      # Guide: models over 27B active parameters are evaluated through an API
# The largest image against max_model_len (image_budget). The 4,096-token limit counts only new tokens, but input plus
# output must fit the model's context window (organizer ruling relayed on 2026-12-10, docs/office_hours_log.md), and vLLM
# rejects a prompt longer than max_model_len. Every MMBU request carries one image.
REPLY_TOKENS = 4096            # the Guide's max new tokens (thinking included): room every request keeps for its reply
PROMPT_MARGIN = 1024           # the prompt besides the image: chat template, vision start/end tokens, question text


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def image_budget(repo: Path, cfg: dict) -> dict | None:
    """The processor's largest image in visual tokens next to max_model_len, from the folder's own
    preprocessor_config.json and the yaml's mm_processor_kwargs (passed to the processor by the runner; a value there
    wins). The Qwen-VL image processors resize an image to at most max_pixels pixels in multiples of side = patch_size x
    merge_size per edge, one visual token per side x side pixels, so no image gives more than max_tokens = max_pixels //
    side^2 tokens. max_pixels: mm_processor_kwargs max_pixels or size.longest_edge, else the config's size.longest_edge
    or max_pixels. needed = max_tokens + REPLY_TOKENS + PROMPT_MARGIN, the least max_model_len that validate accepts;
    room = max_model_len - max_tokens - REPLY_TOKENS, the tokens left for the chat template and the question text next
    to the largest image and a full reply. None when the folder has no readable preprocessor_config.json or no such
    bound, patch or merge size can be read."""
    try:
        pp = json.loads((Path(repo) / "preprocessor_config.json").read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(pp, dict):
        return None
    kw = (cfg or {}).get("mm_processor_kwargs") or {}
    kw = kw if isinstance(kw, dict) else {}
    kw_size = kw.get("size") if isinstance(kw.get("size"), dict) else {}
    pp_size = pp.get("size") if isinstance(pp.get("size"), dict) else {}
    found = [(v, src) for v, src in ((kw.get("max_pixels"), "mm_processor_kwargs max_pixels"),
                                      (kw_size.get("longest_edge"), "mm_processor_kwargs size.longest_edge"),
                                      (pp_size.get("longest_edge"), "preprocessor_config.json size.longest_edge"),
                                      (pp.get("max_pixels"), "preprocessor_config.json max_pixels")) if v is not None]
    patch, merge = pp.get("patch_size"), pp.get("merge_size")
    if not found or not all(_is_int(x) and x > 0 for x in (found[0][0], patch, merge)):
        return None
    max_px, source = found[0]
    side = patch * merge
    mml = (cfg or {}).get("max_model_len")
    out = {"max_pixels": max_px, "source": source, "capped_by_yaml": source.startswith("mm_processor_kwargs"),
           "side": side, "max_tokens": max_px // side ** 2, "max_model_len": mml, "reply_tokens": REPLY_TOKENS,
           "prompt_margin": PROMPT_MARGIN}
    out["needed"] = out["max_tokens"] + REPLY_TOKENS + PROMPT_MARGIN
    out["room"] = mml - out["max_tokens"] - REPLY_TOKENS if _is_int(mml) else None
    return out


def check_image_budget(repo: Path, cfg, mcfg: dict) -> tuple[list[str], dict | None]:
    """(errors, image_budget) of a vision model's folder: max_model_len must hold the largest image, a full reply and
    the prompt margin. Not checked without a vision_config, a preprocessor_config.json or a valid max_model_len (those
    have their own errors)."""
    if not (mcfg.get("vision_config") and (Path(repo) / "preprocessor_config.json").is_file() and isinstance(cfg, dict)
            and _is_int(cfg.get("max_model_len")) and cfg["max_model_len"] > 0):
        return [], None
    lim = image_budget(repo, cfg)
    if lim is None:
        return ["max_model_len cannot be checked against the largest image: preprocessor_config.json (with "
                "mm_processor_kwargs) states no maximum pixel count (size.longest_edge or max_pixels), patch_size and "
                "merge_size"], None
    if cfg["max_model_len"] < lim["needed"]:
        return [f"max_model_len {cfg['max_model_len']:,} < {lim['needed']:,}: the processor turns an image into up to "
                f"{lim['max_tokens']:,} visual tokens ({lim['max_pixels']:,} pixels, {lim['source']}; "
                f"{lim['side']}x{lim['side']} pixels per token), and input plus output must fit max_model_len: "
                f"{REPLY_TOKENS:,} new tokens and a {PROMPT_MARGIN:,}-token margin for the chat template and the "
                "question are needed next to it (vLLM rejects a prompt longer than max_model_len)"], lim
    return [], lim


CARD_FIELDS = ("license", "base_model", "pipeline_tag", "language")


def front_matter(text: str) -> dict | None:
    """The YAML front matter of a Hugging Face model card (between the leading '---' lines), or None."""
    import yaml
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---", 3)
    if end < 0:
        return None
    try:
        meta = yaml.safe_load(text[4:end])
    except yaml.YAMLError:
        return None
    return meta if isinstance(meta, dict) else None


def check_card(repo: Path) -> tuple[list[str], list[str], dict]:
    """README.md model card and licence files (our release rules; see the module docstring)."""
    from package import model_card as M
    errors, warnings = [], []
    card = repo / M.CARD_NAME
    if not card.is_file():
        return [f"missing {M.CARD_NAME} (model card: base model, parameter counts, licence, data disclosure)"], [], {}
    text = card.read_text()
    meta = front_matter(text) or {}
    info = {k: meta.get(k) for k in CARD_FIELDS}
    missing = [k for k in CARD_FIELDS if not meta.get(k)]
    if missing:
        errors.append(f"{M.CARD_NAME} front matter misses {missing}")
    lic = meta.get("license")
    if lic and lic != M.LICENSE_ID:
        warnings.append(f"{M.CARD_NAME} declares licence {lic}, not the decided {M.LICENSE_ID} (MMBU_PLAN.md 12.4b "
                        "item 8)")
    if not (repo / "LICENSE").is_file():
        errors.append("missing LICENSE (the model's licence text)")
    elif lic == M.LICENSE_ID and hashlib.sha256((repo / "LICENSE").read_bytes()).hexdigest() != M.LEGAL_CODE_SHA256:
        errors.append(f"LICENSE is not the CC BY-NC-SA 4.0 legal code that {M.CARD_NAME} declares")
    if not (repo / M.BASE_LICENSE_NAME).is_file():
        errors.append(f"missing {M.BASE_LICENSE_NAME} (the base model's licence text goes with a derivative model)")
    if f"]({M.DATA_LIST_NAME})" in text and not (repo / M.DATA_LIST_NAME).is_file():
        errors.append(f"{M.CARD_NAME} links {M.DATA_LIST_NAME}, which is missing")
    ph = sorted({m.group(0).upper() for m in PLACEHOLDER.finditer(text)})
    if ph:
        warnings.append(f"PLACEHOLDER: {M.CARD_NAME} still has placeholders ({', '.join(ph)})")
    return errors, warnings, info


PUBLIC_TEXT_SUFFIXES = (".md", ".yaml", ".yml", ".json", ".jinja", ".txt")
NOT_PROSE = ("tokenizer.json", "vocab.json", "merges.txt", "model.safetensors.index.json")   # tokens, tensor names


def public_text_files(repo: Path) -> list[Path]:
    """The folder's text files a reader sees: model card, data list, MMBU_EVAL.md, yaml, configuration and template
    files. The vocabulary files and the weight index hold token strings and tensor names, not prose."""
    return sorted(p for p in Path(repo).iterdir()
                  if p.is_file() and p.suffix in PUBLIC_TEXT_SUFFIXES and p.name not in NOT_PROSE)


def check_private(repo: Path) -> list[str]:
    """One error per text file that holds a private reference (package.model_card.private_references)."""
    from package import model_card as M
    errors = []
    for p in public_text_files(repo):
        hits = M.private_references(p.read_text(errors="replace"))
        if hits:
            errors.append(f"{p.name}: private reference {hits[0]!r} must not be published"
                          + (f" (and {len(hits) - 1} more)" if len(hits) > 1 else ""))
    return errors


def check_yaml(cfg, repo: Path) -> tuple[list[str], list[str]]:
    errors, warnings = [], []
    if not isinstance(cfg, dict):
        return ["mmbu_eval.yaml is not a mapping"], []
    extra = sorted(set(cfg) - set(ALLOWED_KEYS))
    if extra:
        errors.append(f"mmbu_eval.yaml: keys not accepted by the Guide: {extra}")
    missing = [k for k in ALLOWED_KEYS if k not in cfg]
    if missing:
        errors.append(f"mmbu_eval.yaml: missing keys {missing}")

    def bad(key, msg):
        errors.append(f"mmbu_eval.yaml: {key} {msg} (got {cfg.get(key)!r})")

    if "team_name" in cfg:
        tn = cfg["team_name"]
        if not isinstance(tn, str) or not tn.strip():
            bad("team_name", "must be a non-empty string")
        elif PLACEHOLDER.search(tn):
            warnings.append("PLACEHOLDER: mmbu_eval.yaml team_name is a placeholder")
    if "track" in cfg and (not _is_int(cfg["track"]) or cfg["track"] not in (1, 2, 3)):
        bad("track", "must be 1, 2 or 3")
    if "dtype" in cfg and cfg["dtype"] not in ("bfloat16", "float16"):
        bad("dtype", "must be bfloat16 or float16")
    if "runner" in cfg and cfg["runner"] not in ("vllm", "transformers"):
        bad("runner", "must be vllm or transformers")
    if "transformers_version" in cfg:
        tv = cfg["transformers_version"]
        if tv is not None and not (isinstance(tv, str) and re.fullmatch(r"\d+\.\d+(\.\d+)?([.\-+]?\w+)*", tv)):
            bad("transformers_version", "must be null or a version string such as \"4.57.1\"")
        if cfg.get("runner") == "transformers" and tv is None:
            errors.append("mmbu_eval.yaml: runner transformers needs transformers_version")
    if "max_model_len" in cfg and (not _is_int(cfg["max_model_len"]) or cfg["max_model_len"] <= 0):
        bad("max_model_len", "must be a positive integer")
    for key in ("trust_remote_code", "enable_thinking"):
        if key in cfg and not isinstance(cfg[key], bool):
            bad(key, "must be true or false")
    if "model_impl" in cfg:
        if cfg["model_impl"] not in ("auto", "transformers"):
            bad("model_impl", "must be auto or transformers")
        elif cfg.get("runner") == "transformers" and cfg["model_impl"] != "auto":
            warnings.append("mmbu_eval.yaml: model_impl only applies to the vLLM runner")
    if "chat_template" in cfg:
        ct = cfg["chat_template"]
        if ct in ("tokenizer", "organizer_default"):
            pass
        elif isinstance(ct, str) and ct.startswith("file:") and ct.endswith(".jinja"):
            rel = ct[len("file:"):]
            p = (repo / rel).resolve()
            if Path(rel).is_absolute() or ".." in Path(rel).parts or not p.is_file():
                bad("chat_template", "file must be a .jinja file inside the repo")
        else:
            bad("chat_template", "must be tokenizer, organizer_default or file:<path>.jinja")
    if "max_new_tokens" in cfg and (not _is_int(cfg["max_new_tokens"]) or not 1 <= cfg["max_new_tokens"] <= 4096):
        bad("max_new_tokens", "must be an integer in 1..4096 (thinking included)")
    if "mm_processor_kwargs" in cfg and not (isinstance(cfg["mm_processor_kwargs"], dict)
                                            and all(isinstance(k, str) for k in cfg["mm_processor_kwargs"])):
        bad("mm_processor_kwargs", "must be a mapping with string keys")
    if "limit_mm_per_prompt" in cfg:
        lm = cfg["limit_mm_per_prompt"]
        if not (isinstance(lm, dict) and lm and all(k in ("image", "video", "audio") and _is_int(v) and v >= 0
                                                    for k, v in lm.items())):
            bad("limit_mm_per_prompt", "must map image/video/audio to non-negative integers")
        elif lm.get("image", 0) < 1:
            bad("limit_mm_per_prompt", "must allow at least one image")
    if "tensor_parallel_size" in cfg and (not _is_int(cfg["tensor_parallel_size"]) or cfg["tensor_parallel_size"] < 1):
        bad("tensor_parallel_size", "must be a positive integer")
    return errors, warnings


def _template_text(repo: Path, cfg: dict) -> str | None:
    ct = cfg.get("chat_template")
    if isinstance(ct, str) and ct.startswith("file:"):
        p = repo / ct[len("file:"):]
        return p.read_text() if p.is_file() else None
    if (repo / "chat_template.jinja").exists():
        return (repo / "chat_template.jinja").read_text()
    tc = repo / "tokenizer_config.json"
    if tc.exists():
        t = json.loads(tc.read_text()).get("chat_template")
        return t if isinstance(t, str) else None
    return None


def _walk_ids(obj, path=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            p = f"{path}.{k}" if path else k
            if (k.endswith("_token_id") or k.endswith("_token_ids")) and v is not None:
                for x in (v if isinstance(v, list) else [v]):
                    if _is_int(x):
                        yield p, x
            else:
                yield from _walk_ids(v, p)
    elif isinstance(obj, list):
        for v in obj:
            yield from _walk_ids(v, path)


def validate(repo: str | Path, final: bool = False, strict_precision: bool = False,
             moe_answers: str | None = None) -> dict:
    """moe_answers: for a Track-3 mixture-of-experts model over the brief's 12B total cap (the unpruned X_U), the
    citation of the organizers' written answers to Q1, Q2 and Q3 (package.param_count.check_answers_citation)."""
    import yaml

    from package.param_count import census, track3_moe_check
    from package.safetensors_io import iter_tensors, read_header

    repo = Path(repo)
    errors: list[str] = []
    warnings: list[str] = []
    info: dict = {"repo": str(repo)}

    # files
    all_files = [p for p in repo.rglob("*") if p.is_file() and ".git" not in p.relative_to(repo).parts]
    forbidden = sorted(str(p.relative_to(repo)) for p in all_files if p.name.lower().endswith(FORBIDDEN_SUFFIXES))
    if forbidden:
        errors.append(f"forbidden weight/pickle files: {forbidden}")
    for name in ("mmbu_eval.yaml", "MMBU_EVAL.md", "config.json"):
        if not (repo / name).is_file():
            errors.append(f"missing required root file {name}")
    weights = sorted(repo.glob("*.safetensors"))
    nested = sorted(str(p.relative_to(repo)) for p in all_files if p.suffix == ".safetensors" and p.parent != repo)
    if not weights:
        errors.append("no .safetensors weights at the repo root")
    if nested:
        warnings.append(f"safetensors files below the root are not loaded as weights: {nested}")
    idx = repo / "model.safetensors.index.json"
    if idx.exists():
        wm = json.loads(idx.read_text()).get("weight_map", {})
        missing_files = sorted({f for f in wm.values() if not (repo / f).is_file()})
        if missing_files:
            errors.append(f"index refers to missing shards {missing_files}")
        names = {}
        for fp in weights:
            for n in read_header(fp)[0]:
                names[n] = fp.name
        wrong = sorted(n for n, f in wm.items() if names.get(n) != f)
        unindexed = sorted(set(names) - set(wm))
        if wrong or unindexed:
            errors.append(f"index inconsistent with shards: {len(wrong)} wrong/missing, {len(unindexed)} unindexed")
    elif len(weights) > 1:
        errors.append("several safetensors files without model.safetensors.index.json")

    # yaml
    cfg = {}
    if (repo / "mmbu_eval.yaml").is_file():
        try:
            cfg = yaml.safe_load((repo / "mmbu_eval.yaml").read_text())
        except yaml.YAMLError as e:
            errors.append(f"mmbu_eval.yaml does not parse: {e}")
            cfg = {}
        e, w = check_yaml(cfg, repo)
        errors += e
        warnings += w
        info["mmbu_eval"] = cfg

    # config, precision
    mcfg = json.loads((repo / "config.json").read_text()) if (repo / "config.json").is_file() else {}
    if "quantization_config" in mcfg or "quantization_config" in mcfg.get("text_config", {}):
        errors.append("config.json has a quantization_config (quantized checkpoints are not accepted)")
    if mcfg.get("auto_map") and isinstance(cfg, dict) and cfg.get("trust_remote_code") is False:
        errors.append("config.json has auto_map (custom code) but trust_remote_code is false")
    py = sorted(str(p.relative_to(repo)) for p in all_files if p.suffix == ".py")
    if py and isinstance(cfg, dict) and cfg.get("trust_remote_code") is False:
        warnings.append(f"python files present but trust_remote_code is false (never executed): {py}")
    if isinstance(cfg, dict) and cfg.get("trust_remote_code") is True:
        warnings.append("trust_remote_code is true: declare it in Step 1; organizers review the code")
    cfg_dtype = mcfg.get("dtype") or mcfg.get("torch_dtype") or mcfg.get("text_config", {}).get("dtype")
    if isinstance(cfg, dict) and cfg_dtype and cfg.get("dtype") and cfg_dtype != cfg.get("dtype"):
        warnings.append(f"config.json dtype {cfg_dtype} differs from mmbu_eval.yaml dtype {cfg.get('dtype')}")
    by_dtype: dict[str, int] = {}
    fp32_stock, other_bad = [], []
    for n, dt, shape, *_ in iter_tensors(weights):
        by_dtype[dt] = by_dtype.get(dt, 0) + 1
        if dt in ("BF16", "F16"):
            continue
        if dt == "F32" and n.endswith(STOCK_FP32_SUFFIXES):
            fp32_stock.append(n)
        else:
            other_bad.append(f"{n}:{dt}")
    info["tensor_dtypes"] = by_dtype
    if other_bad:
        errors.append(f"{len(other_bad)} tensors not BF16/FP16, e.g. {other_bad[:3]}")
    info["stock_fp32_tensors"] = len(fp32_stock)
    if fp32_stock:
        info["stock_fp32_basis"] = ("allowed: organizer e-mail reply relayed by the user 2026-12-04, "
                                    "docs/office_hours_log.md")
        if strict_precision:
            errors.append(f"{len(fp32_stock)} FP32 tensors ({', '.join(STOCK_FP32_SUFFIXES)}), as in the stock "
                          "Qwen3.5 checkpoints (--strict-precision)")
    if "BF16" in by_dtype and "F16" in by_dtype:
        warnings.append("weights mix BF16 and FP16 tensors")

    # tokenizer, processor, template (offline use)
    has_fast = (repo / "tokenizer.json").is_file()
    has_slow = (repo / "vocab.json").is_file() and (repo / "merges.txt").is_file()
    if not (has_fast or has_slow):
        errors.append("no tokenizer files (tokenizer.json or vocab.json + merges.txt)")
    if not (repo / "tokenizer_config.json").is_file():
        errors.append("missing tokenizer_config.json")
    if mcfg.get("vision_config") and not (repo / "preprocessor_config.json").is_file():
        errors.append("vision model without preprocessor_config.json (processor config needed offline)")
    tmpl = _template_text(repo, cfg if isinstance(cfg, dict) else {})
    if isinstance(cfg, dict) and cfg.get("chat_template") in ("tokenizer", None) and not tmpl:
        errors.append("chat_template: tokenizer but no chat template in the repo")
    if tmpl and isinstance(cfg, dict) and isinstance(cfg.get("enable_thinking"), bool) and "enable_thinking" not in tmpl:
        warnings.append("enable_thinking is set but the chat template has no enable_thinking toggle")
    vocab_n = None
    if has_fast:
        tj = json.loads((repo / "tokenizer.json").read_text())
        ids = list(tj.get("model", {}).get("vocab", {}).values()) + [a["id"] for a in tj.get("added_tokens", [])]
        tc = json.loads((repo / "tokenizer_config.json").read_text()) if (repo / "tokenizer_config.json").is_file() else {}
        ids += [int(k) for k in (tc.get("added_tokens_decoder") or {})]
        vocab_n = max(ids) + 1 if ids else 0
        if len(set(ids)) != vocab_n:
            warnings.append(f"tokenizer ids are not contiguous ({len(set(ids))} ids, max {vocab_n - 1})")
    vs = mcfg.get("text_config", {}).get("vocab_size", mcfg.get("vocab_size"))
    emb_rows = {sh[0] for n, dt, sh, *_ in iter_tensors(weights) if n.endswith("embed_tokens.weight")} if weights else set()
    info["vocab"] = {"tokenizer": vocab_n, "config_vocab_size": vs, "embedding_rows": sorted(emb_rows)}
    if vs is not None and emb_rows and emb_rows != {vs}:
        errors.append(f"embedding rows {sorted(emb_rows)} != config vocab_size {vs}")
    if vs is not None and vocab_n is not None and vocab_n > vs:
        errors.append(f"tokenizer has {vocab_n} ids but vocab_size is {vs}")
    gen = json.loads((repo / "generation_config.json").read_text()) if (repo / "generation_config.json").is_file() else {}
    extra_gen = sorted(set(gen) - {"bos_token_id", "eos_token_id", "pad_token_id"})
    if extra_gen:
        errors.append(f"generation_config.json has fields beyond bos/eos/pad: {extra_gen}")
    if vs is not None:
        out_of_range = [f"{p}={i}" for src in (mcfg, gen) for p, i in _walk_ids(src) if not 0 <= i < vs]
        if out_of_range:
            errors.append(f"token ids outside the vocabulary: {out_of_range}")
    native = mcfg.get("text_config", {}).get("max_position_embeddings") or mcfg.get("max_position_embeddings")
    if isinstance(cfg, dict) and _is_int(cfg.get("max_model_len")) and native and cfg["max_model_len"] > native:
        errors.append(f"max_model_len {cfg['max_model_len']} > max_position_embeddings {native}")
    e, info["image_budget"] = check_image_budget(repo, cfg, mcfg)
    errors += e

    # model card and licence files; private references in every text file
    e, w, info["model_card"] = check_card(repo)
    errors += e + check_private(repo)
    warnings += w

    # MMBU_EVAL.md
    if (repo / "MMBU_EVAL.md").is_file():
        md = (repo / "MMBU_EVAL.md").read_text()
        missing_sec = [k for k, rx in MD_SECTIONS.items() if not rx.search(md)]
        if missing_sec:
            errors.append(f"MMBU_EVAL.md misses sections: {missing_sec}")
        ph = sorted({m.group(0).upper() for m in PLACEHOLDER.finditer(md)})
        if ph:
            warnings.append(f"PLACEHOLDER: MMBU_EVAL.md still has placeholders ({', '.join(ph)})")

    # parameters (active = total for a dense model; for a mixture-of-experts model package.param_count counts the
    # routed experts at top_k / num_experts, from config.json)
    if weights:
        c = census(repo)
        track = cfg.get("track") if isinstance(cfg, dict) else None
        info["params"] = {"total": c["total"], "active": c["active"], "by_component": c["by_component"],
                          "tie_word_embeddings": c["tie_word_embeddings"], "has_mtp": c["has_mtp"],
                          "over_27b_active": c["active"] > API_ACTIVE_LIMIT}
        moe = c.get("moe")
        if moe:
            info["params"]["moe"] = {k: moe[k] for k in ("num_experts", "top_k", "routed", "routed_inactive", "router",
                                                         "layers", "formula") if k in moe}
            errors += [f"mixture-of-experts census: {p}" for p in moe["problems"]]
        if track == 3:
            info["params"]["track3_multiplier"] = round((TRACK3_P_REF / c["active"]) ** 0.1, 5)
        if c["has_mtp"]:
            warnings.append("MTP weights present (counted in P, never used by the harness)")
        if c["tie_word_embeddings"] and c["has_lm_head"]:
            errors.append("tied model stores lm_head (double-counted parameters)")
        if c["tie_word_embeddings"] is False and not c["has_lm_head"]:
            errors.append("untied model (tie_word_embeddings: false) without lm_head weights")
        if track == 3 and moe:
            t3 = track3_moe_check(c, moe_answers)
            info["params"]["track3_basis"] = t3["basis"]
            info["params"]["track3_multiplier_total_basis"] = t3["multiplier_total_basis"]
            if t3["waiver"] is not None:
                info["params"]["moe_over_12b_answers"] = t3["waiver"]
            errors += t3["problems"]
            warnings.append("mixture-of-experts Track-3 entry: designate it only with the organizers' written answers "
                            "filed verbatim in docs/office_hours_log.md (MoE addendum U2: Q1 and Q3 for a pruned "
                            "model within 12B total, Q1, Q2 and Q3 for one over it); the multiplier uses active "
                            f"parameters ({info['params']['track3_multiplier']}), "
                            f"{t3['multiplier_total_basis']} if P were the total")
        elif track == 3 and c["total"] >= TRACK3_LIMIT:
            errors.append(f"Track 3 limit: {c['total']:,} >= {TRACK3_LIMIT:,} parameters")
        if moe_answers is not None and not (track == 3 and moe):
            errors.append("--moe-over-12b-answers applies only to a Track-3 mixture-of-experts model")
        if c["active"] > API_ACTIVE_LIMIT:
            warnings.append(f"over 27B active parameters ({c['active']:,}): the Guide evaluates such models through an "
                            "API (endpoint, zero-retention confirmation and keys in the final form; HF weights still "
                            "required)")
    info["size_bytes"] = sum(p.stat().st_size for p in all_files)

    if final:
        promoted = [w for w in warnings if w.startswith("PLACEHOLDER")]
        errors += promoted
        warnings = [w for w in warnings if w not in promoted]
    return {"ok": not errors, "errors": errors, "warnings": warnings, **info}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Validate an MMBU submission folder")
    ap.add_argument("repo", type=Path)
    ap.add_argument("--final", action="store_true", help="placeholders (team name, dev examples) become errors")
    ap.add_argument("--strict-precision", action="store_true", help="FP32 stock-pattern tensors become errors")
    ap.add_argument("--moe-over-12b-answers", dest="moe_answers", default=None, metavar="CITATION",
                    help="Track-3 mixture-of-experts model over the brief's 12B total cap (the unpruned X_U): cite the "
                         "organizers' written answers to Q1, Q2 and Q3 as filed, e.g. "
                         "'docs/office_hours_log.md:31 (Q1, Q2, Q3)' (MoE addendum U2)")
    a = ap.parse_args(argv)
    r = validate(a.repo, final=a.final, strict_precision=a.strict_precision, moe_answers=a.moe_answers)
    print(json.dumps(r, indent=2, default=str))
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
