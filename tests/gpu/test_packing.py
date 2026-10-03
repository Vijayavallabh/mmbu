"""Packing correctness for Qwen3.5 under ms-swift (feat-005).

Run in Env A on a free GPU:
  cd /home/prachh/v/mmbu && CUDA_VISIBLE_DEVICES=<gpu> uv run --project envs/train --no-sync pytest -q tests/gpu

Checks:
1. Packed (padding_free) per-token losses match unpacked per-sample losses: no Gated DeltaNet state
   leaks across packed samples. Uses ms-swift's real template, collator and patched model.
2. Negative control: the same packed batch without cu_seq_lens (stock path) differs measurably, which
   shows test 1 can detect leakage.
3. Text position ids restart at 0 at every packed sample boundary, and packed M-RoPE position ids equal
   the unpacked per-sample ones.
"""
from __future__ import annotations

import os

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("swift")
from PIL import Image  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA GPU")

MODEL = os.environ.get("MMBU_PACKING_TEST_MODEL", "Qwen/Qwen3.5-0.8B-Base")
PACKED_KEYS = ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k")
# Leakage is tested like-for-like: a sample's losses inside a 3-sample pack must equal its losses when it is
# the FIRST sequence of a 2-sample pack (both use ms-swift's FLA varlen kernels). Observed difference: 0.0000.
LEAK_TOL = 1e-3
NEGATIVE_MIN = 0.10   # the leaky path (varlen metadata removed) must differ by at least this on later samples
# Diagnostic bound on the kernel gap between the stock transformers single-sequence path (bf16 torch
# fallback for Gated DeltaNet) and the FLA varlen path used in packed training. Observed: ~0.05 mean.
KERNEL_GAP_MAX = 0.10


def _image(w: int, h: int, seed: int) -> Image.Image:
    g = torch.Generator().manual_seed(seed)
    arr = (torch.rand(h, w, 3, generator=g) * 255).to(torch.uint8).numpy()
    return Image.fromarray(arr)


SAMPLES = [
    {"messages": [{"role": "user", "content": "<image>Which tissue type is shown in this histology patch?"},
                  {"role": "assistant", "content": "The patch shows normal colonic mucosa with regular crypts."}],
     "images": [_image(256, 256, 0)]},
    {"messages": [{"role": "user", "content": "<image>Provide the bounding box of the polyp."},
                  {"role": "assistant", "content": "<answer>[34, 71, 120, 96]</answer>"}],
     "images": [_image(320, 256, 1)]},
    {"messages": [{"role": "user", "content": "<image>What is the most likely diagnosis for this dermoscopic image?"},
                  {"role": "assistant", "content": "The lesion is most consistent with a benign melanocytic nevus."}],
     "images": [_image(288, 352, 2)]},
]


@pytest.fixture(scope="module")
def model_processor():
    from data_engine.guard import assert_allowed_hf_repo
    from swift import get_model_processor

    assert_allowed_hf_repo(MODEL, purpose="eval")
    model, processor = get_model_processor(
        MODEL, torch_dtype=torch.bfloat16, attn_impl="flash_attn", use_hf=True, device_map="cuda")
    model.eval()
    # Mirror the ms-swift trainer: no KV cache during training-style forwards. (The template's
    # pre-forward hook drops per-call kwargs such as use_cache, so set it on the config.)
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    return model, processor


def _template(processor, padding_free: bool):
    from swift import get_template

    t = get_template(processor, max_length=4096, padding_free=padding_free)
    t.set_mode("train")
    return t


def _encode_all(template):
    # packing_row() needs each row's 'length', which encode() only returns with return_length=True
    return [template.encode(dict(s), return_length=True) for s in SAMPLES]


def per_token_loss(model, template, batch: dict) -> torch.Tensor:
    """Float32 per-token CE at every position whose next-token label != -100, in sequence order."""
    labels = batch["labels"]
    inputs = {k: v for k, v in batch.items() if k != "labels"}
    template.register_post_encode_hook([model])
    try:
        with torch.no_grad():
            logits = model(**inputs, use_cache=False).logits.float()[0, :-1]  # training never builds a cache
    finally:
        template.remove_post_encode_hook()
    target = labels[0, 1:].to(logits.device)
    keep = target != -100
    return torch.nn.functional.cross_entropy(logits[keep], target[keep], reduction="none")


def _mean_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return (a - b.to(a.device)).abs().mean().item()


def test_no_state_leakage_across_packed_samples(model_processor):
    model, processor = model_processor
    t_unpacked = _template(processor, padding_free=False)
    t_packed = _template(processor, padding_free=True)
    n = len(SAMPLES)

    unpacked = [per_token_loss(model, t_unpacked, t_unpacked.data_collator([e])) for e in _encode_all(t_unpacked)]
    sizes = [len(u) for u in unpacked]

    # like-for-like reference: sample i as the FIRST sequence of a 2-pack (FLA varlen path)
    first_of_pair = []
    for i in range(n):
        pair = [t_packed.encode(dict(SAMPLES[i]), return_length=True),
                t_packed.encode(dict(SAMPLES[(i + 1) % n]), return_length=True)]
        first_of_pair.append(per_token_loss(model, t_packed, t_packed.data_collator(pair))[:sizes[i]])

    packed = t_packed.data_collator(_encode_all(t_packed))
    assert "cu_seq_lens_q" in packed, f"collator did not emit cu_seq_lens_q: {sorted(packed)}"
    cu = packed["cu_seq_lens_q"].tolist()
    assert len(cu) == n + 1, f"expected {n} packed sequences, cu_seqlens={cu}"
    text_pos = packed["text_position_ids"][0]
    for start in cu[:-1]:
        assert int(text_pos[start]) == 0, f"text position id at boundary {start} is {int(text_pos[start])}"

    full = torch.split(per_token_loss(model, t_packed, dict(packed)), sizes)
    for i in range(n):
        leak = _mean_abs(full[i], first_of_pair[i])
        assert leak < LEAK_TOL, f"sample {i}: 3-pack vs first-of-2-pack mean |dloss| = {leak:.5f} -> state leak"
        gap = _mean_abs(unpacked[i], first_of_pair[i])
        assert gap < KERNEL_GAP_MAX, f"sample {i}: stock vs FLA kernel gap {gap:.4f} exceeds {KERNEL_GAP_MAX}"

    # negative control: without varlen metadata the stock Gated DeltaNet path leaks state across samples
    leaky = {k: v for k, v in packed.items() if k not in PACKED_KEYS}
    leaky_split = torch.split(per_token_loss(model, t_packed, leaky), sizes)
    later = max(_mean_abs(leaky_split[i], first_of_pair[i]) for i in range(1, n))
    assert later > NEGATIVE_MIN, f"negative control too close ({later:.4f}); the test cannot detect leakage"


def test_packed_mrope_positions_match_unpacked(model_processor):
    _, processor = model_processor
    t_unpacked = _template(processor, padding_free=False)
    t_packed = _template(processor, padding_free=True)
    packed = t_packed.data_collator(_encode_all(t_packed))
    cu = packed["cu_seq_lens_q"].tolist()
    for i, enc in enumerate(_encode_all(t_unpacked)):
        single = t_unpacked.data_collator([enc])
        seg = packed["position_ids"][..., cu[i]:cu[i + 1]]
        ref = single["position_ids"]
        assert seg.shape == ref.shape, f"sample {i}: {tuple(seg.shape)} vs {tuple(ref.shape)}"
        assert torch.equal(seg.cpu(), ref.cpu()), f"sample {i}: packed M-RoPE positions differ from unpacked"
