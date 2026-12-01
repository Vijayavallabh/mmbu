"""package/dry_run.py without a GPU: official-protocol conversations, engine arguments from mmbu_eval.yaml, parse rates."""
from __future__ import annotations

import json

import pytest
from PIL import Image

from package import dry_run as D
from package.submission import YAML_DEFAULTS


def _img(tmp_path, name, size, mode="RGB"):
    p = tmp_path / name
    Image.new(mode, size).save(p)
    return str(p)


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
    assert engine == {"model": str(tmp_path), "tokenizer": str(tmp_path), "dtype": "bfloat16", "max_model_len": 16384,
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
    assert r["pass2_fields_n"] == 8 and r["pass2_fields_answered"] == 3
    assert r["pass2_field_status"]["unknown"] == 1 and r["pass2_field_status"]["flat_metadata_object"] == 2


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
