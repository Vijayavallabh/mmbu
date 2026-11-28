"""Training question stems (MMBU 'full context' style; paper Section 3.3 rules: context names specimen, modality,
stain/contrast, preparation and site; no disease names, malignancy terms or acronyms in the context).

These stems are TRAINING templates. MSV uses a separate held-out, human-written bank paraphrased by a different
model family (eval/msv), so validation measures generalization to unseen question wording.
"""
from __future__ import annotations

CLASSIFICATION_STEMS = [
    "Which {opt} is most consistent with the visual characteristics of the {sub}?",
    "Based on the morphology, what is the most likely {opt}?",
    "What is the most likely {opt} shown in this image?",
    "Which {opt} best describes the findings in this image?",
    "Based on the image, which {opt} is present?",
    "Identify the {opt} that is most consistent with this image.",
    "Considering the visual features, what is the {opt}?",
    "What {opt} does this image most likely show?",
    "Which {opt} is most consistent with the features observed in this {sub}?",
    "Based on the appearance in the image, what is the most likely {opt}?",
]
GROUNDED_STEMS = [
    "Which {opt} is most consistent with the region {region}?",
    "Based on the region {region}, what is the most likely {opt}?",
    "What is the most likely {opt} of the area {region}?",
    "Identify the {opt} of the structure {region}.",
    "Considering the region {region}, which {opt} is present?",
    "Which {opt} best describes the region {region}?",
]
REGION_PHRASES_BOX = ["outlined by the bounding box", "marked with a box", "enclosed by the rectangle",
                      "(provided as a bounding box)", "indicated by the drawn box"]
REGION_PHRASES_MASK = ["outlined by the segmentation contour", "highlighted by the mask", "(provided as a segmented mask)",
                       "indicated by the segmentation outlines", "shaded in the overlay"]
DETECTION_STEMS = [
    "Localize the {target} in this image.",
    "Where is the {target}? Provide its bounding box.",
    "Detect the {target} and give its location.",
    "Provide the bounding box of the {target}.",
    "Find every {target} visible in the image.",
]
COUNTING_STEMS = [
    "How many {objects} are visible in this image?",
    "Count the {objects} in the image.",
    "What is the number of {objects} shown?",
]
METADATA_INTRO = [
    "Look at the image provided and identify the following metadata: {fields}.",
    "Identify the following properties of this image: {fields}.",
    "Describe this image by filling in these fields: {fields}.",
]
CONTEXT_WRAPPERS = ["Context: {ctx} is provided. ", "{ctx} is provided. ", "Context: {ctx}. ", "{ctx}. "]
# Aggregate dev statistic (2026-10-04): no dev question starts with "Context:"; keep 10% for robustness.
CONTEXT_WRAPPER_WEIGHTS = [0.05, 0.3, 0.05, 0.6]
RATIONALE_CLS = [
    "The visible features in this {sub} are most consistent with {label}.",
    "Based on the appearance of the image, the findings correspond to {label}.",
    "The morphology and texture observed here match {label}.",
]
RATIONALE_GROUNDED = [
    "The marked region shows features most consistent with {label}.",
    "Within the indicated area, the appearance corresponds to {label}.",
]
RATIONALE_DET = ["The {target} is visible at the reported location.", "The boxed coordinates cover the visible {target}."]
RATIONALE_COUNT = ["Counting each distinct {obj_singular} in the image gives {n}.", "There are {n} {objects} visible."]
# 20 neutral rationale sentences (v8 had 2, which the 0.8B learned as if the rationale were another field;
# progress.md 2026-11-28). No grader-directed strings (docs/compliance.md section 7).
RATIONALE_META = [
    'The acquisition appearance, texture and structures visible in the image support these metadata values.',
    'Contrast, resolution and the visible structures indicate the modality and the region shown.',
    "The visible structures and the image's acquisition characteristics determine these properties.",
    'The field of view, signal pattern and depicted structures support the predicted acquisition and specimen.',
    'Image texture, intensity distribution and the depicted region are consistent with these values.',
    'The appearance of the image, including its contrast and the structures in view, supports these predictions.',
    'These values follow from the imaging characteristics and the structures that are visible.',
    "The image's visual properties, such as contrast and texture, and the visible region indicate these fields.",
    'The structures in view and the way the image was acquired point to these metadata values.',
    'Observable features of the image, including its appearance and the depicted region, support these values.',
    'The visible region and the imaging appearance are consistent with the reported modality and specimen.',
    'Visual cues in the image, such as texture, contrast and the depicted tissue, support the predicted fields.',
    "The predictions rest on the image's acquisition appearance and the tissue or anatomy it shows.",
    'The depicted structures and the characteristic look of this imaging technique indicate these properties.',
    "These fields are inferred from the visible structures and the image's acquisition characteristics.",
    'The image shows features typical of this acquisition, and the visible content indicates the region.',
    'The contrast pattern, resolution and visible tissue support the predicted metadata.',
    'The imaging appearance and the region shown in the image are consistent with these values.',
    'The visible content and the characteristic texture of the image support these metadata predictions.',
    "These values are supported by the image's visual characteristics and the structures it depicts.",
]
# Pass-2 answer containers (the official schema is unknown): fields-only JSON and a rationale + <answer>JSON</answer> tag
# form, besides the JSON-with-rationale container. Placeholders: {keys} = quoted comma-separated field names.
METADATA_FIELDS_ONLY_INSTR = [
    "Respond with a single JSON object containing exactly these keys: {keys}. Output only the JSON object.",
    "Respond with a single JSON object whose keys are exactly the requested fields (snake_case) and whose values are concise strings. Output only the JSON object.",
    "Return only a JSON object with the keys {keys} and short string values, nothing else.",
    "Answer with one JSON object mapping each requested field ({keys}) to its value. Output only the JSON object.",
]
METADATA_TAGS_INSTR = [
    "Give a one-sentence rationale, then put a JSON object with the keys {keys} inside <answer>...</answer>.",
    "Briefly justify your answer in one sentence, then write the JSON object of the requested fields between <answer> and </answer>.",
]
THINK_SENTENCES = ["The image is a {sub}; I will answer directly.", "I will give a concise answer based on the visible features."]
