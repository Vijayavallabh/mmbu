"""Canonical record -> (processed image on disk, training sample) for one task kind (feat-013/014 glue).

Order matters: MMBU stores grounded images with the region overlay baked in at storage resolution, and the
harness then pads / resizes / JPEG-encodes what it loads. So:
  load (16-bit and float safe) -> storage_resize (boxes and masks follow) -> [dihedral transform of eligible CT / MRI
  / PET samples: image, boxes and masks together] -> overlay (grounded tasks) -> harness_steps (JPEG at storage
  geometry, then pad / pre-resize) -> write_view -> tasks.build sample (answer boxes in the transformed stored frame)
  -> size line (W, H of the transformed stored image).
Detection targets stay in the stored frame (see harness_view.py).
Dihedral augmentation (ViewConfig.dihedral_prob, default 0): decided per sample with its own generator seeded from the
record, the task and the sample generator's state (the sample generator itself is not advanced, so every sample that is
not transformed renders exactly as without augmentation). Never for samples whose text (question, options, answer,
rationale), labels (native / target / renderings / synonyms of the classes in the sample) or metadata mention
laterality (LATERALITY: a transformed image would contradict them), and never for datasets whose labels are defined by
image orientation (ORIENTATION_DEPENDENT); such a sample is rendered again without the transform.
Multi-scale storage (ViewConfig.multiscale_prob, default 0; 2026-11-27): an eligible X-ray / CT / MRI sample, chosen
by its own generator like the dihedral decision (multiscale_choice), whose source has a longest side >= 512 px is
stored at a longest side drawn from ViewConfig.multiscale_px instead of 512, before overlays, padding and JPEG;
boxes and masks follow, overlays use the normal stroke widths at that size, and every other draw is unchanged; a
sample the smaller size cannot render (a box under 1 px) is rendered at the standard size instead.
"""
from __future__ import annotations

import hashlib
import random
import re
from pathlib import Path

import numpy as np
from PIL import Image

from data_engine.adapters.masks import segmentation_to_mask
from data_engine.harness_view import (DIHEDRAL_OPS, ViewConfig, dihedral_box, dihedral_image, dihedral_mask, harness_steps,
                                     new_steps, storage_resize, write_view)
from data_engine.overlay import draw_boxes, draw_mask, sample_box_style, sample_mask_style
from data_engine.tasks import build as B

# Mask-grounded samples outline exactly ONE class, the one the sample was planned for (build_shards.class_key, passed as
# task_spec['target']), and answer its one label, as box-grounded samples do: the organizers judge a mask-grounded item
# as a single label (reply of 2026-12-04, docs/office_hours_log.md; docs/compliance.md section 7). Until then a record
# with several classes outlined every class and answered the label set in 60% of its samples (MASK_ALL_CLASSES_PROB),
# unless those classes covered over half of the image. The draw that made that choice is still taken (_render), so
# every later draw of a sample is unchanged: a sample that outlined one class renders byte for byte as before, and only
# the former label-set samples change.
# eval/rotation_probe.LATERALITY, widened so that snake_case labels ('kidney_left') and digits count as word boundaries
LATERALITY = re.compile(r"(?<![a-z])(left|right|lateral|laterality|bilateral|unilateral|contralateral|ipsilateral|lv|rv)"
                        r"(?![a-z])", re.IGNORECASE)
# Datasets whose classes are defined by image orientation, never transformed:
#   msd_task04_hippocampus: 'anterior' / 'posterior' hippocampus on small crops centred on the hippocampus (the split
#     is the head vs body/tail along the anterior-posterior axis; a rotated crop leaves only orientation to tell them);
#   spider_lumbar_spine_mri: 'upper' vs 'lower' endplate change classes on sagittal slices.
ORIENTATION_DEPENDENT = frozenset({"msd_task04_hippocampus", "spider_lumbar_spine_mri"})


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


def _stored_mask(rec: dict, labels: set[str], raw_size, stored_size, op: str | None) -> np.ndarray:
    """Region mask in the stored frame (resized to the stored size, then the sample's dihedral transform)."""
    mask = _resize_mask(_region_mask(rec, labels, raw_size), stored_size)
    return dihedral_mask(mask, op) if op is not None else mask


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


def sample_modality(entry: dict, rec: dict) -> str:
    """The registry-card modality of a record (per-class overrides of its image-level label win)."""
    meta = dict(entry.get("metadata") or {})
    native = (rec.get("labels") or [None])[0]
    meta.update(((entry.get("metadata") or {}).get("per_class_overrides") or {}).get(native, {}) or {})
    return str(meta.get("modality") or "").lower()


def dihedral_choice(entry: dict, rec: dict, kind: str, rng: random.Random, cfg: ViewConfig) -> str | None:
    """The dihedral transform of this sample, or None. Uses its own generator (seeded from the record, the task and the
    sample generator's state, which is not advanced), so the decision is deterministic per sample."""
    if cfg.dihedral_prob <= 0 or entry.get("id") in ORIENTATION_DEPENDENT or entry.get("dihedral_augment") is False:
        return None
    if sample_modality(entry, rec) not in cfg.dihedral_modalities:
        return None
    state = hashlib.sha1(repr(rng.getstate()).encode()).hexdigest()
    arng = random.Random(f"dihedral|{rec['dataset_id']}|{rec['relpath']}|{kind}|{state}")
    if arng.random() >= cfg.dihedral_prob:
        return None
    return DIHEDRAL_OPS[arng.randrange(len(DIHEDRAL_OPS))]


def multiscale_choice(entry: dict, rec: dict, kind: str, rng: random.Random, cfg: ViewConfig) -> int | None:
    """The stored longest side of this sample under multi-scale storage, or None. Like dihedral_choice it uses its own
    generator (seeded from the record, the task and the sample generator's state, which is not advanced), so the
    decision is deterministic per sample and independent of the dihedral one. _render applies it only when the source
    image's longest side is at least cfg.multiscale_min_source."""
    if cfg.multiscale_prob <= 0 or sample_modality(entry, rec) not in cfg.multiscale_modalities:
        return None
    state = hashlib.sha1(repr(rng.getstate()).encode()).hexdigest()
    mrng = random.Random(f"multiscale|{rec['dataset_id']}|{rec['relpath']}|{kind}|{state}")
    if mrng.random() >= cfg.multiscale_prob:
        return None
    lo, hi = cfg.multiscale_px
    return mrng.randint(int(lo), int(hi))


def _sample_label_texts(entry: dict, sample: dict, view: dict, kind: str) -> list[str]:
    """Label strings of the classes a sample is about, with their registry target / renderings / synonyms."""
    if kind == "grounded_box":
        names = view.get("box_labels") or []
    elif kind == "grounded_mask":
        names = view.get("mask_labels") or []
    elif kind == "detection":
        names = [view["detection_target"]] if view.get("detection_target") else (view.get("box_labels") or [])
    elif kind == "counting":
        names = list(view.get("labels") or []) + list(view.get("box_labels") or [])
    elif kind == "metadata":                               # Pass 2 never names the image's classes
        names = []
    else:
        names = view.get("labels") or []
    by_native = {lab["native"]: lab for lab in entry.get("labels") or []}
    out = []
    for n in names:
        lab = by_native.get(n) or {}
        out += [str(n), str(lab.get("target") or "")] + [str(x) for x in lab.get("renderings") or []] + \
            [str(x) for x in lab.get("synonyms") or []]
    return out


def _documentation_key(key: str) -> bool:
    """A metadata key that documents the card instead of describing the image: provenance, *_provenance (e.g.
    specificity_provenance) and *_note (e.g. submodality_note). Free text never rendered into a sample."""
    return key == "provenance" or key.endswith(("_provenance", "_note"))


def mentions_laterality(entry: dict, rec: dict, sample: dict, view: dict, kind: str) -> bool:
    """Does the sample's text, the labels of its classes or a metadata value of the card (its class override applied;
    documentation keys are not metadata values, _documentation_key) mention laterality?"""
    meta = dict(entry.get("metadata") or {})
    native = (rec.get("labels") or [None])[0]
    meta.update(((entry.get("metadata") or {}).get("per_class_overrides") or {}).get(native, {}) or {})
    texts = [str(m.get("content") or "") for m in sample.get("messages") or []]
    texts += _sample_label_texts(entry, sample, view, kind)
    texts += [str(v) for k, v in meta.items() if k != "per_class_overrides" and not _documentation_key(k) and v]
    return any(LATERALITY.search(t) for t in texts)


def render(entry: dict, rec: dict, kind: str, rng: random.Random, out_dir, cfg: ViewConfig | None = None,
           task_spec: dict | None = None) -> dict:
    """kind: ungrounded_classification | grounded_box | grounded_mask | detection | counting | metadata.
    With ViewConfig.dihedral_prob > 0, an eligible sample may be transformed (dihedral_choice); a transformed sample
    that mentions laterality is rendered again, untransformed, from the same generator state."""
    cfg = cfg or ViewConfig()
    side = multiscale_choice(entry, rec, kind, rng, cfg)   # drawn once: a laterality re-render keeps the same size
    op = dihedral_choice(entry, rec, kind, rng, cfg)
    if op is None:
        return _render_sized(entry, rec, kind, rng, out_dir, cfg, task_spec, None, side)
    state = rng.getstate()
    sample, view = _render_sized(entry, rec, kind, rng, out_dir, cfg, task_spec, op, side, return_view=True)
    if not mentions_laterality(entry, rec, sample, view, kind):
        return sample
    first = sample.get("images") or []
    rng.setstate(state)
    sample = _render_sized(entry, rec, kind, rng, out_dir, cfg, task_spec, None, side)
    for p in first:                                        # the discarded transformed image, if its name differs
        if p not in (sample.get("images") or []):
            Path(p).unlink(missing_ok=True)
    sample["dihedral_skip"] = "laterality"
    return sample


def _render_sized(entry, rec, kind, rng, out_dir, cfg, task_spec, op, side, return_view: bool = False):
    """_render with multi-scale storage; a sample that cannot be rendered at the smaller stored size (a target box under
    1 px per side, which the overlay cannot draw and which would give a zero-size answer box, or a mask that vanishes)
    is rendered again at the standard size from the same generator state, so it renders exactly as without the option
    ('multiscale_skip')."""
    if side is None:
        return _render(entry, rec, kind, rng, out_dir, cfg, task_spec, op, return_view=return_view)
    state = rng.getstate()
    try:
        return _render(entry, rec, kind, rng, out_dir, cfg, task_spec, op, return_view=return_view, side=side)
    except ValueError:
        rng.setstate(state)
        out = _render(entry, rec, kind, rng, out_dir, cfg, task_spec, op, return_view=return_view)
        (out[0] if return_view else out)["multiscale_skip"] = "render_error"
        return out


def _render(entry: dict, rec: dict, kind: str, rng: random.Random, out_dir, cfg: ViewConfig,
            task_spec: dict | None, op: str | None, return_view: bool = False, side: int | None = None):
    task_spec = task_spec or {}
    if kind == "ungrounded_classification" and len(rec.get("labels") or []) != 1:
        raise ValueError(f"ungrounded classification needs exactly one image-level label: {rec['relpath']}")
    img = load_image(rec["image"])
    raw_size = img.size
    boxes = [tuple(b) for b in rec.get("boxes") or []]
    # multi-scale storage (multiscale_choice): only a source whose longest side is >= multiscale_min_source is stored
    # at the drawn side; boxes scale with the image here and masks are resized to the stored frame (_stored_mask)
    ms = side if side is not None and max(raw_size) >= cfg.multiscale_min_source else None
    img, sboxes = storage_resize(img, boxes, cfg, rng, max_side=ms)
    if ms is not None and kind in ("grounded_box", "detection"):  # a target box must keep >= 1 px per side (drawable,
        target = task_spec.get("target")                          # and no zero-size answer box): else standard size
        if any(b[2] < 1 or b[3] < 1 for b, lab in zip(sboxes, rec.get("box_labels") or []) if target in (None, lab)):
            raise ValueError("a target box is under 1 px at the multi-scale size")
    stored_pre = img.size                                  # stored frame before the dihedral transform
    if op is not None:
        img = dihedral_image(img, op)
        sboxes = [dihedral_box(b, op, *stored_pre) for b in sboxes]
    view = dict(rec)
    if kind == "grounded_box":
        want = [j for j, lab in enumerate(rec["box_labels"]) if lab == task_spec.get("target")]
        i = rng.choice(want) if want else rng.randrange(len(sboxes))
        img = draw_boxes(img, [sboxes[i]], sample_box_style(rng))
        view.update(boxes=[list(sboxes[i])], box_labels=[rec["box_labels"][i]])
    elif kind == "grounded_mask":                          # one concept (see the note above LATERALITY)
        present = sorted(set(rec.get("mask_labels") or [s["label"] for s in rec.get("segments") or []]))
        target = task_spec.get("target") if task_spec.get("target") in present else None
        chosen = [target] if target else [rng.choice(present)]
        if len(present) > 1:
            rng.random()                                   # the former all-classes draw: later draws stay unchanged
        mask = _stored_mask(rec, set(chosen), raw_size, stored_pre, op)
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
        view["detection_target"] = target
        sample = B.detection(entry, view, rng, target)
    elif kind == "counting":
        objects, singular = (task_spec["objects"], task_spec["singular"]) if "objects" in task_spec \
            else B.counting_objects(entry, view)
        sample = B.counting(entry, view, rng, objects, singular)
    elif kind == "metadata":
        sample = B.metadata(entry, view, rng, task_spec.get("vocab"), task_spec.get("meta_style_weights"))
    else:
        raise ValueError(f"unknown task kind {kind!r}")
    if cfg.size_line_prob > 0 and rng.random() < cfg.size_line_prob:
        _add_size_line(sample, steps["stored_size"])
    if op is not None:
        steps["dihedral"] = op
    if ms is not None:
        steps["multiscale"] = ms
    sample.update(sample_id=key, source={"dataset_id": rec["dataset_id"], "relpath": rec["relpath"], "group": rec["group"]},
                  view_steps={k: v for k, v in steps.items()}, stored_size=list(steps["stored_size"]))
    if op is not None:
        sample["dihedral"] = op
    if ms is not None:
        sample["multiscale"] = ms
    return (sample, view) if return_view else sample
