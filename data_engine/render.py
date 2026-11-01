"""Canonical record -> (processed image on disk, training sample) for one task kind (feat-013/014 glue).

Order matters: MMBU stores grounded images with the region overlay baked in at storage resolution, and the
harness then pads / resizes / JPEG-encodes what it loads. So:
  load (16-bit and float safe) -> storage_resize (boxes and masks follow) -> overlay (grounded tasks)
  -> harness_steps (JPEG at storage geometry, then pad / pre-resize) -> write_view -> tasks.build sample.
Detection targets stay in the stored frame (see harness_view.py).
"""
from __future__ import annotations

import hashlib
import random
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.masks import segmentation_to_mask
from data_engine.harness_view import ViewConfig, harness_steps, new_steps, storage_resize, write_view
from data_engine.overlay import draw_boxes, draw_mask, sample_box_style, sample_mask_style
from data_engine.tasks import build as B

MASK_ALL_CLASSES_PROB = 0.6     # mask-grounded: outline every annotated class (label-set answer) vs one class
MASK_ALL_MAX_COVERAGE = 0.5     # ...but never when those classes cover most of the image (whole-scene label maps,
                                # e.g. surgical scenes): a label list for the whole frame is not a grounded question


def load_image(path) -> Image.Image:
    """Open any PIL-readable image as RGB; 16-bit / int / float images are windowed to 8 bit (0.5-99.5 pct)."""
    im = Image.open(path)
    if im.mode in ("I;16", "I;16B", "I;16L", "I", "F"):
        a = np.asarray(im).astype(np.float32)
        lo, hi = np.percentile(a, [0.5, 99.5])
        hi = hi if hi > lo else lo + 1.0
        im = Image.fromarray((np.clip((a - lo) / (hi - lo), 0, 1) * 255).round().astype(np.uint8))
    if im.mode == "RGBA":                              # flatten like qwen-vl-utils to_rgb
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[3])
        return bg
    return im.convert("RGB")


def _region_mask(rec: dict, labels: set[str], raw_size: tuple[int, int]) -> np.ndarray:
    w, h = raw_size
    if rec.get("mask"):
        lm = np.asarray(Image.open(rec["mask"])).astype(np.int64)
        keep = [int(v) for v, lab in (rec.get("mask_values") or {}).items() if lab in labels]
        return np.isin(lm, keep)
    out = np.zeros((h, w), bool)
    for seg in rec.get("segments") or []:
        if seg["label"] in labels:
            out |= segmentation_to_mask(seg["segmentation"], w, h)
    return out


def _resize_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    if (mask.shape[1], mask.shape[0]) == tuple(size):
        return mask
    return np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(size, Image.NEAREST)) > 127


def _add_size_line(sample: dict, stored_size) -> None:
    """Put the original-size statement right after the image placeholder of the user turn, where the inference-side
    chat processor puts it (eval.harness_replica.run_vllm --size-line). W, H = the stored image, before pad / resize."""
    from eval.harness_replica.prompts import size_line
    for m in sample["messages"]:
        if m["role"] == "user" and m["content"].startswith("<image>"):
            m["content"] = "<image>" + size_line(*stored_size) + "\n" + m["content"][len("<image>"):]
            sample["size_line"] = True
            return
    raise ValueError("no user turn starting with <image>")


def render(entry: dict, rec: dict, kind: str, rng: random.Random, out_dir, cfg: ViewConfig | None = None,
           task_spec: dict | None = None) -> dict:
    """kind: ungrounded_classification | grounded_box | grounded_mask | detection | counting | metadata."""
    cfg = cfg or ViewConfig()
    task_spec = task_spec or {}
    if kind == "ungrounded_classification" and len(rec.get("labels") or []) != 1:
        raise ValueError(f"ungrounded classification needs exactly one image-level label: {rec['relpath']}")
    img = load_image(rec["image"])
    raw_size = img.size
    boxes = [tuple(b) for b in rec.get("boxes") or []]
    img, sboxes = storage_resize(img, boxes, cfg, rng)
    view = dict(rec)
    if kind == "grounded_box":
        want = [j for j, lab in enumerate(rec["box_labels"]) if lab == task_spec.get("target")]
        i = rng.choice(want) if want else rng.randrange(len(sboxes))
        img = draw_boxes(img, [sboxes[i]], sample_box_style(rng))
        view.update(boxes=[list(sboxes[i])], box_labels=[rec["box_labels"][i]])
    elif kind == "grounded_mask":
        present = sorted(set(rec.get("mask_labels") or [s["label"] for s in rec.get("segments") or []]))
        target = task_spec.get("target") if task_spec.get("target") in present else None
        single = [target] if target else [rng.choice(present)]
        chosen = present if (len(present) == 1 or rng.random() < MASK_ALL_CLASSES_PROB) else single
        mask = _resize_mask(_region_mask(rec, set(chosen), raw_size), img.size)
        if len(chosen) > 1 and mask.mean() > MASK_ALL_MAX_COVERAGE:
            chosen = single
            mask = _resize_mask(_region_mask(rec, set(chosen), raw_size), img.size)
        if not mask.any():
            raise ValueError(f"empty region mask for {rec['relpath']}")
        img = draw_mask(img, mask, sample_mask_style(rng))
        view.update(mask_labels=chosen)
    elif kind == "detection":
        view.update(boxes=[list(b) for b in sboxes])
    steps = new_steps(img.size)
    img = harness_steps(img, cfg, rng, steps)
    key = hashlib.sha1(f"{rec['dataset_id']}|{rec['relpath']}|{kind}|{rng.random()}".encode()).hexdigest()[:20]
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    view["image"] = write_view(img, steps, Path(out_dir) / key)
    if kind == "ungrounded_classification":
        sample = B.ungrounded(entry, view, rng)
    elif kind in ("grounded_box", "grounded_mask"):
        sample = B.grounded(entry, view, rng, kind)
    elif kind == "detection":
        target = task_spec.get("target") or rng.choice(sorted(set(view["box_labels"])))
        sample = B.detection(entry, view, rng, target)
    elif kind == "counting":
        objects, singular = (task_spec["objects"], task_spec["singular"]) if "objects" in task_spec \
            else B.counting_objects(entry, view)
        sample = B.counting(entry, view, rng, objects, singular)
    elif kind == "metadata":
        sample = B.metadata(entry, view, rng, task_spec.get("vocab"))
    else:
        raise ValueError(f"unknown task kind {kind!r}")
    if cfg.size_line_prob > 0 and rng.random() < cfg.size_line_prob:
        _add_size_line(sample, steps["stored_size"])
    sample.update(sample_id=key, source={"dataset_id": rec["dataset_id"], "relpath": rec["relpath"], "group": rec["group"]},
                  view_steps={k: v for k, v in steps.items()}, stored_size=list(steps["stored_size"]))
    return sample
