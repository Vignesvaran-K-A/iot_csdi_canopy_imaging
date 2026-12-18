import json
import time
import logging
from collections import OrderedDict
from typing import Dict, Any, Optional, List

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F_nn
import torchvision
import torchvision.ops as ops
import torchvision.transforms.functional as F_tv
from torchvision.ops import DeformConv2d
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from PIL import Image

from .config import DEVICE, MODEL_SPECS, resolve_artifact_path

logger = logging.getLogger("dl_portal_segmenter")

CLASS_NAMES = [
    "background",
    "leaf",
    "flower",
    "bud",
    "pre_mature_pod",
    "mature_pod",
    "post_mature_pod",
]

# BGR colors matching UI badges
CLASS_COLORS_BGR = {
    1: (94, 197, 34),    # leaf (Green)
    2: (153, 72, 236),   # flower (Pink/Magenta)
    3: (8, 179, 234),    # bud (Amber/Yellow)
    4: (22, 115, 249),   # pre_mature_pod (Orange)
    5: (68, 68, 239),    # mature_pod (Red)
    6: (247, 85, 168),   # post_mature_pod (Purple)
}

DEFAULT_THRESHOLDS = {
    "model1": {1: 0.55, 2: 0.50, 3: 0.60, 4: 0.50, 5: 0.60, 6: 0.65},
    "baseline": {1: 0.70, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50, 6: 0.50},
}

TARGET_SIZE = (1024, 768)


class CoordinateAttention(nn.Module):
    """Directional X/Y Coordinate Attention for small canopy organs."""

    def __init__(self, channels: int, reduction: int = 16):
        super().__init__()
        mid = max(8, channels // reduction)
        self.conv1 = nn.Conv2d(channels, mid, kernel_size=1, bias=False)
        self.gn = nn.GroupNorm(min(8, mid), mid)
        self.act = nn.SiLU(inplace=True)
        self.conv_h = nn.Conv2d(mid, channels, kernel_size=1, bias=True)
        self.conv_w = nn.Conv2d(mid, channels, kernel_size=1, bias=True)

    def forward(self, x):
        _, _, h, w = x.shape
        x_h = F_nn.adaptive_avg_pool2d(x, (h, 1))
        x_w = F_nn.adaptive_avg_pool2d(x, (1, w)).permute(0, 1, 3, 2)
        y = torch.cat([x_h, x_w], dim=2)
        y = self.act(self.gn(self.conv1(y)))
        y_h, y_w = torch.split(y, [h, w], dim=2)
        y_w = y_w.permute(0, 1, 3, 2)
        return x * torch.sigmoid(self.conv_h(y_h)) * torch.sigmoid(self.conv_w(y_w))


class DeformableCoordFPNBlock(nn.Module):
    """Deformable 3x3 spatial refinement + Coordinate Attention with zero-init residual gate."""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.offset_conv = nn.Conv2d(channels, 2 * 3 * 3, kernel_size=3, padding=1)
        nn.init.zeros_(self.offset_conv.weight)
        nn.init.zeros_(self.offset_conv.bias)
        self.deform_conv = DeformConv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.gn = nn.GroupNorm(32, channels)
        self.act = nn.SiLU(inplace=True)
        self.coord_attn = CoordinateAttention(channels, reduction=16)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        offsets = torch.tanh(self.offset_conv(x)) * 4.0
        out = self.act(self.gn(self.deform_conv(x, offsets)))
        return x + self.gamma * self.coord_attn(out)


class AttentionDeformableFPN(nn.Module):
    """Wraps torchvision FPN with Deformable + Coordinate Attention blocks."""

    def __init__(self, base_fpn, out_channels: int = 256):
        super().__init__()
        self.base_fpn = base_fpn
        self.refine = nn.ModuleDict({
            "0": DeformableCoordFPNBlock(out_channels),
            "1": DeformableCoordFPNBlock(out_channels),
            "2": DeformableCoordFPNBlock(out_channels),
            "3": DeformableCoordFPNBlock(out_channels),
        })
        self.pool_attn = CoordinateAttention(out_channels, reduction=16)

    def forward(self, x):
        feats = self.base_fpn(x)
        out = OrderedDict()
        for k, v in feats.items():
            if k in self.refine:
                out[k] = self.refine[k](v)
            elif k == "pool":
                out[k] = self.pool_attn(v)
            else:
                out[k] = v
        return out


def build_baseline_maskrcnn(num_classes: int = 7):
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(weights=None, weights_backbone=None)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def build_model1_attn_deform_maskrcnn(num_classes: int = 7):
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        box_detections_per_img=150,
        rpn_post_nms_top_n_test=1000,
    )
    model.backbone.fpn = AttentionDeformableFPN(model.backbone.fpn, out_channels=256)
    model.rpn.anchor_generator = AnchorGenerator(
        sizes=((16,), (32,), (64,), (128,), (256,)),
        aspect_ratios=((0.5, 1.0, 2.0),) * 5,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


_MODEL_CACHE: Dict[str, Any] = {}
_THRESH_CACHE: Dict[str, Dict[int, float]] = {}


def get_all_models_status() -> Dict[str, Any]:
    """Returns availability, loaded state, and device metadata for all registered models."""
    models_status = {}
    for key, spec in MODEL_SPECS.items():
        w_path = resolve_artifact_path(spec["env_weights"], spec["weights_filename"])
        c_path = resolve_artifact_path(spec["env_calib"], spec["calib_filename"])
        thresh = _THRESH_CACHE.get(key, DEFAULT_THRESHOLDS[key])
        models_status[key] = {
            "key": key,
            "display_name": spec["display_name"],
            "available": w_path is not None,
            "weights_path": str(w_path) if w_path else None,
            "calibration_found": c_path is not None,
            "loaded": key in _MODEL_CACHE,
            "thresholds": {CLASS_NAMES[k]: v for k, v in thresh.items()},
        }
    return {
        "device": DEVICE,
        "default_model": "model1" if models_status["model1"]["available"] else "baseline",
        "models": models_status,
    }


def get_loaded_model(model_key: str = "model1"):
    """Lazy-loads requested model ('model1' or 'baseline') and its calibrated thresholds."""
    if model_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model_key '{model_key}'. Choose from {list(MODEL_SPECS.keys())}.")

    if model_key in _MODEL_CACHE:
        return _MODEL_CACHE[model_key], _THRESH_CACHE[model_key]

    spec = MODEL_SPECS[model_key]
    w_path = resolve_artifact_path(spec["env_weights"], spec["weights_filename"])
    if w_path is None:
        raise FileNotFoundError(f"Weights '{spec['weights_filename']}' not found for {spec['display_name']}.")

    thresholds = dict(DEFAULT_THRESHOLDS[model_key])
    c_path = resolve_artifact_path(spec["env_calib"], spec["calib_filename"])
    if c_path is not None:
        with open(c_path, "r", encoding="utf-8") as f:
            cal = json.load(f)
        for k, v in cal.get("optimal_thresholds", {}).items():
            thresholds[int(k)] = float(v)

    logger.info(f"Loading {spec['display_name']} from {w_path} on {DEVICE}...")
    model = build_model1_attn_deform_maskrcnn(len(CLASS_NAMES)) if model_key == "model1" else build_baseline_maskrcnn(len(CLASS_NAMES))
    model.load_state_dict(torch.load(str(w_path), map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()

    _MODEL_CACHE[model_key] = model
    _THRESH_CACHE[model_key] = thresholds
    return model, thresholds


def _draw_detections_on_canvas(base_bgr, disp_w, disp_h, final_boxes, final_labels, final_scores, final_masks, sx_disp, sy_disp):
    canvas = cv2.resize(base_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA)
    overlay = canvas.copy()
    for idx in range(len(final_boxes)):
        lbl_id = int(final_labels[idx])
        cname = CLASS_NAMES[lbl_id]
        conf = float(final_scores[idx])
        color = CLASS_COLORS_BGR.get(lbl_id, (255, 255, 255))
        bx = final_boxes[idx]
        box_disp = [
            int(round(bx[0] * sx_disp)),
            int(round(bx[1] * sy_disp)),
            int(round(bx[2] * sx_disp)),
            int(round(bx[3] * sy_disp)),
        ]
        mask_disp = cv2.resize(final_masks[idx], (disp_w, disp_h), interpolation=cv2.INTER_NEAREST)
        overlay[mask_disp > 0] = color
        contours, _ = cv2.findContours(mask_disp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
        cv2.rectangle(canvas, (box_disp[0], box_disp[1]), (box_disp[2], box_disp[3]), color, 2)

        label_txt = f"{cname}: {conf:.2f}"
        (tw, th), baseline = cv2.getTextSize(label_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        y_txt = max(box_disp[1], th + 8)
        cv2.rectangle(canvas, (box_disp[0], y_txt - th - 6), (box_disp[0] + tw + 8, y_txt + baseline), color, -1)
        cv2.putText(canvas, label_txt, (box_disp[0] + 4, y_txt - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (15, 23, 42), 2, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.38, canvas, 0.62, 0, canvas)
    return canvas


def segment_hsie_image(
    hsie_bgr: np.ndarray,
    model_key: str = "model1",
    display_base_bgr: Optional[np.ndarray] = None,
    secondary_display_bgr: Optional[np.ndarray] = None,
    conf_override: Optional[float] = None,
    nms_iou: float = 0.35,
) -> Dict[str, Any]:
    """Runs single-pass segmentation on HSIE image and renders RGB + HSIE overlays."""
    model, thresholds = get_loaded_model(model_key)
    t0 = time.perf_counter()

    orig_h, orig_w = hsie_bgr.shape[:2]
    hsie_rgb = cv2.cvtColor(hsie_bgr, cv2.COLOR_BGR2RGB)
    pil_resized = Image.fromarray(hsie_rgb).resize(TARGET_SIZE, Image.BILINEAR)
    img_tensor = F_tv.to_tensor(pil_resized).unsqueeze(0).to(DEVICE)

    use_amp = DEVICE.startswith("cuda") and torch.cuda.is_available()
    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp):
            preds = model(img_tensor)[0]

    scores = preds["scores"].float().cpu()
    labels = preds["labels"].cpu()
    boxes = preds["boxes"].float().cpu()
    masks = preds["masks"].float().cpu()

    keep_indices = [
        i for i in range(len(scores))
        if float(scores[i].item()) >= (float(conf_override) if conf_override is not None else thresholds.get(int(labels[i].item()), 0.50))
    ]

    if keep_indices:
        fb, fl, fs, fm = boxes[keep_indices], labels[keep_indices], scores[keep_indices], masks[keep_indices]
        nms_keep = ops.nms(fb, fs, iou_threshold=nms_iou)
        final_boxes = fb[nms_keep].numpy()
        final_labels = fl[nms_keep].numpy()
        final_scores = fs[nms_keep].numpy()
        final_masks = (fm[nms_keep, 0].numpy() >= 0.5).astype(np.uint8)
    else:
        final_boxes = np.zeros((0, 4), dtype=np.float32)
        final_labels = np.zeros((0,), dtype=np.int64)
        final_scores = np.zeros((0,), dtype=np.float32)
        final_masks = np.zeros((0, TARGET_SIZE[1], TARGET_SIZE[0]), dtype=np.uint8)

    max_side = max(orig_h, orig_w)
    disp_scale = min(1.0, 1280.0 / max_side) if max_side > 1280 else 1.0
    disp_w = max(1, int(round(orig_w * disp_scale)))
    disp_h = max(1, int(round(orig_h * disp_scale)))

    sx_orig, sy_orig = orig_w / TARGET_SIZE[0], orig_h / TARGET_SIZE[1]
    sx_disp, sy_disp = disp_w / TARGET_SIZE[0], disp_h / TARGET_SIZE[1]

    base_canvas = display_base_bgr if display_base_bgr is not None else hsie_bgr
    primary_overlay = _draw_detections_on_canvas(base_canvas, disp_w, disp_h, final_boxes, final_labels, final_scores, final_masks, sx_disp, sy_disp)
    secondary_overlay = (
        _draw_detections_on_canvas(secondary_display_bgr, disp_w, disp_h, final_boxes, final_labels, final_scores, final_masks, sx_disp, sy_disp)
        if secondary_display_bgr is not None else None
    )

    counts = {cname: 0 for cname in CLASS_NAMES[1:]}
    detections: List[Dict[str, Any]] = []
    for idx in range(len(final_boxes)):
        lbl_id = int(final_labels[idx])
        cname = CLASS_NAMES[lbl_id]
        bx = final_boxes[idx]
        counts[cname] += 1
        detections.append({
            "id": idx + 1,
            "class_id": lbl_id,
            "label": cname,
            "confidence": round(float(final_scores[idx]), 4),
            "box": [int(round(bx[0] * sx_orig)), int(round(bx[1] * sy_orig)), int(round(bx[2] * sx_orig)), int(round(bx[3] * sy_orig))],
            "area_px": int(final_masks[idx].sum()),
        })

    seg_ms = (time.perf_counter() - t0) * 1000.0
    counts["total"] = len(detections)
    return {
        "overlay_bgr": primary_overlay,
        "secondary_overlay_bgr": secondary_overlay,
        "counts": counts,
        "detections": detections,
        "seg_ms": round(seg_ms, 1),
        "model_key": model_key,
        "model_display_name": MODEL_SPECS[model_key]["display_name"],
    }
