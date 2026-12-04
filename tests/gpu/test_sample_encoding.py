"""Our training samples, as ms-swift encodes them, condition on exactly what the shipped chat template feeds the
model at inference (feat-013; Env A, CPU is enough).

- labels = (empty think block, unless the sample carries its own think) + assistant content + <|im_end|>\\n
- prompt tokens + the template's thinking prefix == HF apply_chat_template(..., add_generation_prompt=True)
  with enable_thinking False (non-thinking samples) or True (thinking-branch samples), image runs collapsed.
- box coordinates and label strings pass through byte-identical (ms-swift norm_bbox must not touch them).
"""
from __future__ import annotations

import os
import random
import re

import pytest

pytest.importorskip("torch")
pytest.importorskip("swift")

TRAIN_MODEL = os.environ.get("MMBU_ENCODE_TEST_MODEL", "Qwen/Qwen3.5-2B-Base")
TEMPLATE_MODEL = os.environ.get("MMBU_TEMPLATE_MODEL", "Qwen/Qwen3.5-2B")     # source of the shipped template
EMPTY_THINK = "<think>\n\n</think>\n\n"


def _collapse(text: str) -> str:
    return re.sub(r"(<\|image_pad\|>)+", "<|image_pad|>", text)


@pytest.fixture(scope="module")
def stack(tmp_path_factory):
    from PIL import Image
    from swift import get_processor, get_template
    from transformers import AutoProcessor

    from data_engine.guard import assert_allowed_hf_repo
    for m in (TRAIN_MODEL, TEMPLATE_MODEL):
        assert_allowed_hf_repo(m, purpose="eval")
    img = tmp_path_factory.mktemp("enc") / "img.png"
    Image.new("RGB", (96, 64), (120, 90, 60)).save(img)
    proc = get_processor(TRAIN_MODEL, use_hf=True)
    tpl = get_template(proc)
    tpl.set_mode("train")
    hf = AutoProcessor.from_pretrained(TEMPLATE_MODEL)
    return tpl, proc.tokenizer, hf, str(img)


def _hf_messages(messages):
    out = []
    for m in messages:
        if m["role"] == "user" and m["content"].startswith("<image>"):
            out.append({"role": "user", "content": [{"type": "image"}, {"type": "text", "text": m["content"][len("<image>"):]}]})
        else:
            out.append({"role": m["role"], "content": [{"type": "text", "text": m["content"]}]})
    return out


def _samples():
    from data_engine.tasks import build as B
    from tests.test_tasks import ENTRY, REC
    rng = random.Random(7)
    out = []
    for i in range(120):
        kind = i % 4
        if kind == 0:
            out.append(B.ungrounded(ENTRY, REC, rng))
        elif kind == 1:
            out.append(B.detection(ENTRY, REC, rng, "polyp"))
        elif kind == 2:
            out.append(B.grounded(ENTRY, dict(REC, mask_labels=REC["mask_labels"][:1]), rng, "grounded_mask"))
        else:
            out.append(B.metadata(ENTRY, REC, rng))
    return out


def test_labels_and_prompts_match_shipped_template(stack):
    tpl, tok, hf, img = stack
    covered = set()
    for s in _samples():
        enc = tpl.encode({"messages": s["messages"], "images": [img]})
        ids, labels = enc["input_ids"], enc["labels"]
        first = next(i for i, t in enumerate(labels) if t != -100)
        assert all(t == -100 for t in labels[:first]) and all(t != -100 for t in labels[first:])
        content = s["messages"][-1]["content"]
        think = content.startswith("<think>\n")
        assert tok.decode(labels[first:]) == ("" if think else EMPTY_THINK) + content + "<|im_end|>\n"

        prompt = _collapse(tok.decode(ids[:first]))
        want = hf.apply_chat_template(_hf_messages(s["messages"][:-1]), add_generation_prompt=True,
                                      tokenize=False, enable_thinking=think)
        got = prompt + ("<think>\n" if think else EMPTY_THINK)
        assert got == _collapse(want), (s["container"], got[-200:], want[-200:])
        covered.add((s["task"], s["container"].split(":")[0], think, s["messages"][0]["role"]))
    tasks = {c[0] for c in covered}
    assert {"ungrounded_classification", "detection", "grounded_mask", "metadata"} <= tasks
    assert {True, False} <= {c[2] for c in covered} and {"system", "user"} <= {c[3] for c in covered}
