"""package/dry_run.py without vLLM or a GPU: request construction, engine arguments from mmbu_eval.yaml, parse
accounting and memory bookkeeping.

The dry run must send what the official protocol replica (eval.harness_replica.run_official) sends: the ORIGINAL image
(Submission Guide: "The original image is passed to your processor"; only the RGB conversion), the Pass-1 stand-in
prompt, and the published Pass-2 prompt naming the fields in the brief's order. Images here are synthetic.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from eval.harness_replica import prompts as P
from eval.harness_replica.run_official import ordered_fields
from package import dry_run as D
from package.submission import YAML_DEFAULTS

GT = {"body_part": "chest", "medical_domain": "pulmonology", "modality": "x-ray", "specimen": "human",
      "submodality": "radiograph"}                       # MSV metadata items store the fields in alphabetical order


@pytest.fixture
def rows(tmp_path):
    p = tmp_path / "img.png"
    Image.new("L", (300, 200), 128).save(p)
    p1 = [{"id": "a", "question": "Which finding is shown?", "task": "classification | pneumonia", "image": str(p)}]
    p2 = [{"id": "m", "question": "q", "metadata_gt": dict(GT), "image": str(p)}]
    return p1, p2


def _image(conv):
    return next(c["image_pil"] for c in conv[-1]["content"] if c["type"] == "image_pil")


def _text(conv):
    return next(c["text"] for c in conv[-1]["content"] if c["type"] == "text")


def _img(tmp_path, name, size, mode="RGB"):
    p = tmp_path / name
    Image.new(mode, size).save(p)
    return str(p)


def test_default_sends_the_original_image_rgb_unpadded(rows):
    c1, c2 = D.build_conversations(*rows)
    for conv in (c1[0], c2[0]):
        im = _image(conv)
        assert im.size == (300, 200) and im.mode == "RGB"


def test_pad_flag_keeps_the_old_padded_variant(rows):
    c1, c2 = D.build_conversations(*rows, pad=True)
    assert _image(c1[0]).size == (512, 512) and _image(c2[0]).size == (512, 512)


def test_prompts_match_the_official_protocol_replica(rows):
    p1, p2 = rows
    c1, c2 = D.build_conversations(p1, p2)
    want1 = P.pass1_messages(p1[0]["question"], p1[0]["task"])
    assert [m["role"] for m in c1[0]] == [m["role"] for m in want1]
    assert c1[0][0] == want1[0] and _text(c1[0]) == want1[-1]["content"]
    want2 = P.pass2_messages(ordered_fields(GT))
    assert len(c2[0]) == 1 and c2[0][0]["role"] == "user" and _text(c2[0]) == want2[-1]["content"]
    assert "for this example: modality, submodality, specimen, body part, medical domain" in _text(c2[0])


def test_conversations_pass_the_original_image_and_the_official_prompts(tmp_path):
    p1 = [{"id": "a", "question": "Which organ is shown?", "task": "classification | x",
           "image": _img(tmp_path, "a.png", (100, 60))}]
    p2 = [{"id": "b", "image": _img(tmp_path, "b.png", (700, 300), "RGBA"),
           "metadata_gt": {"body_part": "prostate", "medical_domain": "urology", "modality": "mri",
                           "specimen": "homo sapiens", "submodality": "structural mri"}}]
    c1, c2 = D.build_conversations(p1, p2)
    assert [m["role"] for m in c1[0]] == ["system", "user"]
    img, text = c1[0][-1]["content"]
    assert img["type"] == "image_pil" and img["image_pil"].size == (100, 60) and img["image_pil"].mode == "RGB"
    assert text["text"].startswith("Which organ is shown?") and '"final_answer"' in text["text"]
    assert [m["role"] for m in c2[0]] == ["user"]
    img, text = c2[0][-1]["content"]
    assert img["image_pil"].size == (700, 300) and img["image_pil"].mode == "RGB"
    # fields in the brief's order (modality, submodality, specimen, body part, stain, medical domain), plain words
    assert text["text"].endswith("Requested metadata fields for this example: "
                                 "modality, submodality, specimen, body part, medical domain")
    c1p, _ = D.build_conversations(p1, [], pad=True)
    assert c1p[0][-1]["content"][0]["image_pil"].size == (512, 512)


def test_original_image_equals_what_run_official_loads(tmp_path):
    from eval.harness_replica.run_official import load_image
    path = _img(tmp_path, "c.png", (90, 70), "RGBA")
    a, b = D._load_image(path, pad=False), load_image(path)
    assert a.mode == b.mode and a.size == b.size and a.tobytes() == b.tobytes()


def test_conversations_check_every_image_path_with_the_quarantine_guard(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr("data_engine.guard.assert_not_quarantined", lambda p: seen.append(str(p)))
    a, b = _img(tmp_path, "a.png", (8, 8)), _img(tmp_path, "b.png", (8, 8))
    D.build_conversations([{"id": "a", "question": "q", "task": "t", "image": a}],
                          [{"id": "b", "image": b, "metadata_gt": {"modality": "mri"}}])
    assert seen == [a, b]


def test_engine_args_follow_the_yaml_and_record_deviations(tmp_path):
    y = dict(YAML_DEFAULTS, team_name="T", mm_processor_kwargs={"max_pixels": 1000})
    engine, chat_kw, dev = D.engine_args(tmp_path, y)
    assert engine == {"model": str(tmp_path), "tokenizer": str(tmp_path), "dtype": "bfloat16", "max_model_len": 32768,
                      "trust_remote_code": False, "model_impl": "auto", "limit_mm_per_prompt": {"image": 1},
                      "tensor_parallel_size": 1, "seed": 0, "mm_processor_kwargs": {"max_pixels": 1000}}
    assert chat_kw == {"chat_template_kwargs": {"enable_thinking": False}} and dev == []
    (tmp_path / "t.jinja").write_text("T")
    engine, chat_kw, dev = D.engine_args(tmp_path, dict(y, chat_template="file:t.jinja", enable_thinking=True),
                                         gpu_mem=0.5, gdn_prefill_backend="triton")
    assert engine["gpu_memory_utilization"] == 0.5 and engine["gdn_prefill_backend"] == "triton"
    assert chat_kw == {"chat_template_kwargs": {"enable_thinking": True}, "chat_template": "T"}
    assert len(dev) == 1 and "gdn_prefill_backend" in dev[0]
    with pytest.raises(SystemExit):
        D.engine_args(tmp_path, dict(y, chat_template="organizer_default"))


def test_parse_rates_count_statuses_and_fields(rows):
    p1, p2 = rows
    p2 = p2 * 4
    off = json.dumps({"predicted_metadata": {"modality": "x-ray", "submodality": "radiograph", "specimen": "human",
                                             "body part": "chest", "medical_domain": "unknown"},
                      "perception_rationale": "r"})
    flat = json.dumps({"modality": "x-ray", "body part": "chest"})
    missing = json.dumps({"predicted_metadata": {"modality": "x-ray"}, "perception_rationale": "r"})
    r = D.parse_rates(p1, ['{"final_answer": "pneumonia", "rationale": "r"}'], p2,
                      [off, flat, missing, "no json here"], opened_think=False)
    assert r["pass1_parse_ok"] == 1 and r["pass1_n"] == 1 and r["pass1_status"] == {"ok": 1}
    assert r["pass2_parse_ok"] == 2 and r["pass2_n"] == 4
    assert r["pass2_status"] == {"ok": 2, "flat_metadata_object": 1, "no_json_object:plain_text": 1}
    f = r["pass2_fields"]
    assert f["requested"] == 20 and f["ok"] == 4 + 1 and f["unknown"] == 1 and f["missing"] == 4
    assert f["ok_fraction"] == pytest.approx(5 / 20)


def test_parse_rates_count_fields_and_unknowns():
    gt = {"body_part": "prostate", "modality": "mri"}
    p2_rows = [{"metadata_gt": gt}] * 4
    p2_out = [json.dumps({"predicted_metadata": {"modality": "mri", "body part": "prostate"}, "perception_rationale": "r"}),
              json.dumps({"predicted_metadata": {"modality": "unknown", "body_part": "prostate"}}),
              json.dumps({"modality": "mri", "body_part": "prostate"}),          # flat object: no predicted_metadata
              "no json here"]
    p1_out = [json.dumps({"final_answer": "liver", "rationale": "r"}), json.dumps({"answer": "liver"})]
    r = D.parse_rates([{}, {}], p1_out, p2_rows, p2_out, opened_think=False)
    assert (r["pass1_parse_ok"], r["pass1_n"], r["pass2_parse_ok"], r["pass2_n"]) == (1, 2, 2, 4)
    f = r["pass2_fields"]
    assert f["requested"] == 8 and f["ok"] == 3
    assert f["by_status"]["unknown"] == 1 and f["by_status"]["flat_metadata_object"] == 2


def test_agreement_counts_identical_replies():
    assert D.agreement(["a", "b", "c"], ["a", "x"]) == "1/2"
    assert D.agreement([], []) == "0/0"


def test_apps_memory_splits_own_and_other_processes_on_one_gpu():
    text = ("GPU-aaa, 100, 70000\nGPU-aaa, 101, 500\nGPU-aaa, 999, 1200\nGPU-bbb, 100, 9000\n"
            "GPU-aaa, [N/A], [N/A]\n\n")
    assert D.apps_memory(text, "GPU-aaa", {100, 101}) == (70500, 1200)
    assert D.apps_memory(text, "GPU-ccc", {100}) == (0, 0)
    assert D.apps_memory("", "GPU-aaa", {1}) == (0, 0)


def test_engine_memory_settings_reads_the_resolved_fraction():
    from types import SimpleNamespace as NS

    class CacheConfig034:
        gpu_memory_utilization = None
        enable_extensible_kv_cache = True

        @property
        def resolved_gpu_memory_utilization(self):
            return 1.0 if self.gpu_memory_utilization is None else self.gpu_memory_utilization

    llm = NS(llm_engine=NS(vllm_config=NS(cache_config=CacheConfig034())))
    assert D.engine_memory_settings(llm) == {"gpu_memory_utilization": 1.0, "extensible_kv_cache": True}
    llm030 = NS(llm_engine=NS(vllm_config=NS(cache_config=NS(gpu_memory_utilization=0.92))))
    assert D.engine_memory_settings(llm030) == {"gpu_memory_utilization": 0.92, "extensible_kv_cache": None}
    assert D.engine_memory_settings(NS()) == {}


TIMING = {"pass1_s_per_request_batched": 0.0051, "pass2_s_per_request_batched": 0.0069,
          "pass1_s_per_request_sequential": 0.095, "pass2_s_per_request_sequential": 0.181}
MEM = {"before": 0, "peak": 76667, "peak_minus_before": 76667, "own_processes_peak": 76650, "other_processes_peak": 0}


def test_resources_record_the_fraction_the_engine_resolved_and_count_requests():
    r = D.resources_summary(1459540288, MEM, {"gpu_memory_utilization": 0.92}, None, 1000, 600, TIMING)
    assert (r["gpu_memory_utilization"], r["gpu_memory_utilization_set_by"]) == (0.92, "vLLM default")
    assert r["n_requests"] == 1600 and (r["n_pass1_requests"], r["n_pass2_requests"]) == (1000, 600)
    assert "n_questions" not in r
    assert (r["s_per_q_batched"], r["s_per_q_sequential"]) == (0.012, 0.276)       # one Pass-1 + one Pass-2 request
    assert (r["weights_gib"], r["peak_gib"], r["own_processes_peak_gib"]) == (1.36, 74.9, 74.9)
    r = D.resources_summary(1, MEM, {"gpu_memory_utilization": 0.2}, 0.2, 50, 50, TIMING)
    assert (r["gpu_memory_utilization"], r["gpu_memory_utilization_set_by"]) == (0.2, "--gpu-mem")
    r = D.resources_summary(1, MEM, {}, None, 1, 1, TIMING)                         # engine settings not readable
    assert r["gpu_memory_utilization"] is None and r["gpu_memory_utilization_set_by"] == "vLLM default"


def test_no_hard_coded_default_memory_fraction():
    src = Path(D.__file__).read_text()
    assert "(0.9)" not in src and "n_questions" not in src


def test_recorded_env_keeps_behaviour_variables_and_no_paths(monkeypatch):
    monkeypatch.setenv("VLLM_USE_FLASHINFER_SAMPLER", "0")
    monkeypatch.setenv("VLLM_CACHE_ROOT", "/some/private/cache")
    monkeypatch.delenv("VLLM_ATTENTION_BACKEND", raising=False)
    env = D.recorded_env()
    assert env["VLLM_USE_FLASHINFER_SAMPLER"] == "0"
    assert "VLLM_CACHE_ROOT" not in env and "VLLM_ATTENTION_BACKEND" not in env


def test_pad_and_no_pad_together_are_refused(tmp_path, monkeypatch, capsys):
    """rc1-t3's guard: --no-pad (the default, kept for old scripts) and --pad contradict each other; the dry run must
    stop instead of letting the last flag win. Nothing runs (run() is replaced); the item files are not MSV files, so
    the flag parsing is a smoke use (eval.msv: --non-selection)."""
    pads = []
    keys = ("timing", "memory_mib", "engine_memory", "resources", "parse", "sequential", "truncated", "deviations",
            "images")
    monkeypatch.setattr(D, "run", lambda *a, **k: pads.append(a[7]) or dict.fromkeys(keys))
    base = ["--repo", str(tmp_path), "--p1", "p1.jsonl", "--p2", "p2.jsonl", "--out", str(tmp_path / "o"),
            "--gpu-index", "0", "--non-selection", "smoke"]
    for flags in (["--pad", "--no-pad"], ["--no-pad", "--pad"]):
        with pytest.raises(SystemExit) as e:
            D.main(base + flags)
        assert e.value.code == 2 and "contradict" in capsys.readouterr().err
    assert pads == []
    for flags, pad in (([], False), (["--no-pad"], False), (["--pad"], True)):
        assert D.main(base + flags) == 0
        assert pads.pop() is pad, flags
