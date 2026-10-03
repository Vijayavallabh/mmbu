import random

import numpy as np
from PIL import Image

from data_engine.harness_view import ViewConfig, harness_view, smart_resize_qwen_vl_utils
from data_engine.overlay import OverlayStyle, draw_boxes, draw_mask, mask_to_box
from eval.harness_replica.scoring import iou_xywh


def test_smart_resize_matches_known_organizer_cases():
    # cases simulated in the organizer-pipeline research (qwen-vl-utils 0.0.14 defaults, factor 28)
    assert smart_resize_qwen_vl_utils(512, 512) == (504, 504)
    assert smart_resize_qwen_vl_utils(614, 816) == (616, 812)
    assert smart_resize_qwen_vl_utils(1024, 1280) == (1036, 1288)


def test_boxes_stay_in_stored_frame_through_pad_and_preresize():
    img = Image.new("RGB", (300, 200), (90, 90, 90))
    cfg = ViewConfig(native_prob=0.0, pad_prob=1.0, pre_resize_prob=1.0, jpeg_prob=1.0)
    out, boxes, steps = harness_view(img, [(10, 20, 50, 40)], cfg, random.Random(0))
    assert steps["stored_size"] == (300, 200) and steps["pad"] and steps["pre_resize"]
    assert boxes == [(10, 20, 50, 40)]                  # padding is right/bottom; target frame unchanged
    assert out.size == (504, 504)                      # 512 canvas pre-resized to factor 28


def test_storage_resize_scales_boxes():
    img = Image.new("RGB", (1024, 768))
    cfg = ViewConfig(native_prob=0.0, pad_prob=0.0, pre_resize_prob=0.0, jpeg_prob=0.0)
    out, boxes, steps = harness_view(img, [(100, 100, 200, 100)], cfg, random.Random(0))
    assert out.size == (512, 384) and boxes == [(50, 50, 100, 50)]


def test_overlays_and_mask_box():
    img = Image.new("RGB", (64, 64), (0, 0, 0))
    boxed = draw_boxes(img, [(10, 10, 20, 20)], OverlayStyle((0, 255, 0), 2, "outline", 1.0))
    a = np.asarray(boxed)
    assert tuple(a[10, 15]) == (0, 255, 0) and tuple(a[20, 20]) == (0, 0, 0)
    mask = np.zeros((64, 64), bool)
    mask[30:40, 5:25] = True
    assert mask_to_box(mask) == (5, 30, 20, 10)
    filled = np.asarray(draw_mask(img, mask, OverlayStyle((255, 0, 0), 1, "contour+fill", 0.5)))
    assert filled[30, 5, 0] == 255 and 100 < filled[35, 15, 0] < 160    # contour solid, interior blended
    assert iou_xywh(mask_to_box(mask), (5, 30, 20, 10)) == 1.0
