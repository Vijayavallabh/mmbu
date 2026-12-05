"""Prompt routing for the local harness replica.

The tag-format texts are copied verbatim from the public MMBU dev-set card (they describe the evaluation
protocol; reading them is allowed as "understanding benchmark design"). The PDF says the final harness
will request JSON, so JSON containers are provided as variants until the official schema arrives.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

DEV_CARD_SYSTEM = (
    "You are a medical vision-language assistant evaluating biomedical images.\n"
    "Analyze the image and question carefully and provide a concise rationale.\n"
    "After the rationale, put your final committed answer inside\n"
    "<answer>...</answer>. Put only the answer inside the tags—no reasoning,\n"
    "explanation, or surrounding text. Follow the answer-format instructions in\n"
    "the user message."
)

SUFFIX_SINGLE = (
    "Output format: After your rationale, output only the concise class label\n"
    "inside <answer> tags, for example <answer>glioblastoma</answer>. Do not\n"
    "include a letter, rationale, or additional explanation inside the tags."
)
# SUFFIX_MULTI is the organizers' wording for mask-grounded ('from segmentation') items and stays verbatim. They judge
# such an item as a single label (reply of 2026-12-04, docs/office_hours_log.md): our training targets, RL reward and
# scorers answer and accept one label under it, and the JSON containers' SEG_MULTI text below mirrors it unchanged.
SUFFIX_MULTI = (
    "Output format: After your rationale, output the applicable class label or\n"
    "labels inside <answer> tags. If multiple labels apply, separate them with a\n"
    "comma and a space, for example <answer>effusion, cardiomegaly</answer>. Do\n"
    "not include rationale or additional explanation inside the tags."
)
SUFFIX_DETECTION = (
    "Output format: After your rationale, output the bounding box or boxes inside\n"
    "<answer> tags using pixel coordinates from the image shown and the format\n"
    "[x, y, width, height]. Do not use normalized 0–1 coordinates. For one box,\n"
    "use <answer>[x, y, width, height]</answer>. For multiple boxes, use\n"
    "<answer>[[x1, y1, width1, height1], [x2, y2, width2, height2]]</answer>.\n"
    "Do not include rationale or additional text inside the tags."
)


class TaskKind(str, Enum):
    DETECTION = "detection"
    SEG_MULTI = "segmentation_multilabel"
    DET_SINGLE = "detection_grounded_single"
    SINGLE = "single_answer"          # plain classification, classification | ..., counting | ...


def route_task(task: str) -> TaskKind:
    """Dev-card routing on the `task` string."""
    t = task.strip().lower()
    if t.startswith("object detection"):
        return TaskKind.DETECTION
    if "from segmentation" in t:
        return TaskKind.SEG_MULTI
    if "from detection" in t:
        return TaskKind.DET_SINGLE
    return TaskKind.SINGLE


def tag_suffix(kind: TaskKind) -> str:
    return {TaskKind.DETECTION: SUFFIX_DETECTION, TaskKind.SEG_MULTI: SUFFIX_MULTI}.get(kind, SUFFIX_SINGLE)


@dataclass(frozen=True)
class JsonContainer:
    """A JSON output contract variant. The official schema replaces these once published."""
    name: str
    answer_key: str
    rationale_key: str
    answer_first: bool

    def instruction(self, kind: TaskKind) -> str:
        what = {
            TaskKind.DETECTION: 'the bounding box(es) as [x, y, width, height] in pixel coordinates of the image shown '
                                '(a list of such lists for multiple boxes)',
            TaskKind.SEG_MULTI: 'the applicable class label or labels (comma-separated if several)',
        }.get(kind, 'only the concise class label')
        keys = (f'"{self.answer_key}", "{self.rationale_key}"' if self.answer_first
                else f'"{self.rationale_key}", "{self.answer_key}"')
        return (f"Respond with a single JSON object with keys {keys}. "
                f'"{self.rationale_key}" is a concise rationale; "{self.answer_key}" is {what}. '
                "Output only the JSON object, with no code fences or extra text.")


JSON_CONTAINERS = [
    JsonContainer("rationale_answer", "answer", "rationale", answer_first=False),
    JsonContainer("final_answer_rationale", "final_answer", "rationale", answer_first=True),
    JsonContainer("answer_reasoning", "answer", "reasoning", answer_first=True),
]


def size_line(width: int, height: int) -> str:
    """The original-image-size statement our chat processor may add (organizer reply, Discord 2026-10-27: the original
    size is not in the official prompt, and our chat processor may add it). W and H are the dimensions of the image as
    the harness loads it, before any pad / resize / crop / tile. One fixed wording for training and inference."""
    return f"Original image size: width={int(width)} pixels, height={int(height)} pixels."


def build_messages(question: str, task: str, container: str = "tags", system: bool = True) -> list[dict]:
    """Chat messages (text part only; the image is attached by the runner).

    container: "tags" (dev-card protocol) or the name of a JsonContainer.
    """
    kind = route_task(task)
    if container == "tags":
        user = f"{question}\n\n{tag_suffix(kind)}"
        sys_text = DEV_CARD_SYSTEM
    else:
        jc = next(c for c in JSON_CONTAINERS if c.name == container)
        user = f"{question}\n\n{jc.instruction(kind)}"
        sys_text = "You are a medical vision-language assistant evaluating biomedical images."
    msgs = [{"role": "system", "content": sys_text}] if system else []
    msgs.append({"role": "user", "content": user})
    return msgs


# --- official two-pass protocol (MMBU Challenge Submission Guide; challenge brief, public copy of 2026-10-07) ----------
# Pass 1: the official prompt text is not published; the brief says the model "returns a JSON object containing a final
# answer and a rationale" and the Guide calls the scored value "the answer". The replica's stand-in is the JSON container
# whose keys follow the brief's wording ("final_answer", then "rationale"), fixed a priori (never chosen on dev data).
# official_parse.parse_pass1 reads only this key. Switch here once the official prompt is published.
PASS1_CONTAINER = "final_answer_rationale"
PASS1_ANSWER_KEY = next(c.answer_key for c in JSON_CONTAINERS if c.name == PASS1_CONTAINER)


def pass1_messages(question: str, task: str) -> list[dict]:
    """Pass-1 chat messages (text only; the runner attaches the image to the last user turn)."""
    return build_messages(question, task, container=PASS1_CONTAINER, system=True)


def pass2_messages(fields) -> list[dict]:
    """Pass-2 chat messages: the brief's published Pass-2 prompt (eval.metadata_eval.OFFICIAL_PASS2, verbatim except the
    field list) naming the example's annotated fields in plain words ("body part"). No system prompt, as in
    eval.metadata_eval --instruction official."""
    from eval.metadata_eval import OFFICIAL_PASS2
    words = ", ".join(str(f).replace("_", " ") for f in fields)
    return [{"role": "user", "content": OFFICIAL_PASS2.format(fields=words)}]
