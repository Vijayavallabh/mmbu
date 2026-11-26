"""Official-protocol runner plumbing (no GPU: a fake LLM stands in for vLLM)."""
from types import SimpleNamespace

from eval.harness_replica import run_official as R
from eval.harness_replica.prompts import pass1_messages, pass2_messages

THINK_TEMPLATE = "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n"
NOTHINK_TEMPLATE = "<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


class FakeTok:
    def __init__(self, template):
        self.template = template

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        return self.template.format(u=msgs[-1]["content"])


class FakeLLM:
    def __init__(self, template):
        self.tok, self.seen = FakeTok(template), None

    def get_tokenizer(self):
        return self.tok

    def chat(self, convs, sp, use_tqdm=False):
        self.seen = (convs, sp)
        out = SimpleNamespace(text='{"final_answer": "x", "rationale": "r"}', token_ids=[1, 2, 3], finish_reason="stop")
        return [SimpleNamespace(outputs=[out]) for _ in convs]


def test_generate_attaches_original_image_and_detects_thinking():
    img = object()
    msgs = [pass1_messages("Q?", "classification | x")]
    llm = FakeLLM(NOTHINK_TEMPLATE)
    rows, opened, _ = R.generate(llm, msgs, [img], sp="SP")
    assert opened is False and rows == [{"raw": '{"final_answer": "x", "rationale": "r"}', "n_tokens": 3,
                                         "truncated": False}]
    conv = llm.seen[0][0]
    assert conv[-1]["content"][0] == {"type": "image_pil", "image_pil": img}      # the image object, untouched
    assert conv[-1]["content"][1]["text"] == msgs[0][-1]["content"] and llm.seen[1] == "SP"
    assert msgs[0][-1]["content"] == conv[-1]["content"][1]["text"]               # caller's messages not mutated
    _, opened, _ = R.generate(FakeLLM(THINK_TEMPLATE), [pass2_messages(["modality"])], [img], sp="SP")
    assert opened is True


def test_pass2_fields_in_brief_order():
    gt = {"body_part": "heart", "medical_domain": "cardiology", "modality": "mri", "specimen": "homo sapiens",
          "submodality": "structural mri", "stain": "none"}
    assert R.ordered_fields(gt) == ["modality", "submodality", "specimen", "body_part", "stain", "medical_domain"]


def test_protocol_constants():
    assert R.MAX_NEW_TOKENS == 4096 and R.MAX_MODEL_LEN == 16384


def test_size_line_follows_the_image_like_training_renders():
    from PIL import Image
    msgs = pass1_messages("Locate the lesion.", "object detection | x")
    out = R.add_size_line(msgs, Image.new("RGB", (640, 480)))
    assert out[-1]["content"].startswith("Original image size: width=640 pixels, height=480 pixels.\nLocate the lesion.")
    assert msgs[-1]["content"].startswith("Locate the lesion.")          # input messages untouched
    conv = R.with_image(out, Image.new("RGB", (640, 480)))[-1]["content"]
    assert conv[0]["type"] == "image_pil" and conv[1]["text"].startswith("Original image size:")
