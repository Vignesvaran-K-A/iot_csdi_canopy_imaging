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
from torchvision.ops import DeformConv2d, FeaturePyramidNetwork, MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool
from torchvision.models.detection import MaskRCNN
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
    "model3": {1: 0.40, 2: 0.35, 3: 0.80, 4: 0.80, 5: 0.50, 6: 0.35},
    "baseline": {1: 0.70, 2: 0.50, 3: 0.50, 4: 0.50, 5: 0.50, 6: 0.50},
}

FIELD_RECALL_THRESHOLDS = {1: 0.38, 2: 0.42, 3: 0.45, 4: 0.45, 5: 0.48, 6: 0.50}
HIGH_RECALL_THRESHOLDS = {1: 0.30, 2: 0.35, 3: 0.38, 4: 0.38, 5: 0.40, 6: 0.42}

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
    model = torchvision.models.detection.maskrcnn_resnet50_fpn(
        weights=None,
        weights_backbone=None,
        box_detections_per_img=150,
    )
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
        rpn_post_nms_top_n_test=1200,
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


def _pos2d(h: int, w: int, dim: int, device: torch.device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    om = 1.0 / (10000 ** (torch.arange(dim // 4, device=device) / (dim // 4)))
    ox, oy = x.flatten()[:, None] * om[None], y.flatten()[:, None] * om[None]
    return torch.cat([ox.sin(), ox.cos(), oy.sin(), oy.cos()], 1)


class GlobalBlock(nn.Module):
    """2 Transformer encoder layers on C5 feature map with zero-init residual projection."""

    def __init__(self, c_in: int, d: int = 256, layers: int = 2, heads: int = 8):
        super().__init__()
        self.down, self.up = nn.Conv2d(c_in, d, 1), nn.Conv2d(d, c_in, 1)
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        B, _, H, W = x.shape
        t = self.down(x).flatten(2).transpose(1, 2)
        t = t + _pos2d(H, W, t.shape[-1], x.device).to(t.dtype)
        t = self.enc(t).transpose(1, 2).reshape(B, -1, H, W)
        return x + self.up(t)


class HybridBackbone(nn.Module):
    """ConvNeXt-Tiny multi-scale CNN stem + GlobalBlock Transformer + FPN."""

    def __init__(self, use_transformer: bool = True):
        super().__init__()
        f = torchvision.models.convnext_tiny(weights=None).features
        self.s1 = nn.Sequential(f[0], f[1])
        self.s2 = nn.Sequential(f[2], f[3])
        self.s3 = nn.Sequential(f[4], f[5])
        self.s4 = nn.Sequential(f[6], f[7])
        self.glob = GlobalBlock(768) if use_transformer else nn.Identity()
        self.fpn = FeaturePyramidNetwork([96, 192, 384, 768], 256, extra_blocks=LastLevelMaxPool())
        self.out_channels = 256

    def forward(self, x):
        c2 = self.s1(x)
        c3 = self.s2(c2)
        c4 = self.s3(c3)
        c5 = self.glob(self.s4(c4))
        return self.fpn(OrderedDict([("0", c2), ("1", c3), ("2", c4), ("3", c5)]))


def _cbr(in_ch: int, out_ch: int, dilation: int = 1):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=dilation, dilation=dilation),
        nn.GroupNorm(32, out_ch),
        nn.ReLU(inplace=True),
    )


class DualScaleMaskHead(nn.Module):
    """Fine 28x28 branch + coarse 14x14 dilated context branch for Mask R-CNN."""

    def __init__(self, channels: int = 256, dual: bool = True):
        super().__init__()
        self.dual = dual
        if dual:
            self.fine = nn.Sequential(_cbr(channels, channels), _cbr(channels, channels))
            self.coarse = nn.Sequential(_cbr(channels, channels), _cbr(channels, channels, 2))
            self.fuse = nn.Sequential(nn.Conv2d(2 * channels, channels, 1), nn.ReLU(inplace=True), _cbr(channels, channels))
        else:
            self.fine = nn.Sequential(_cbr(channels, channels), _cbr(channels, channels), _cbr(channels, channels), _cbr(channels, channels))

    def forward(self, x):
        f = self.fine(x)
        if not self.dual:
            return f
        co = F_nn.interpolate(self.coarse(F_nn.avg_pool2d(x, 2)), size=f.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f, co], 1))


def build_model3_convnext_hybrid(num_classes: int = 7, use_transformer: bool = True, dual: bool = True):
    anchors = AnchorGenerator(((16,), (32,), (64,), (128,), (256,)), ((0.5, 1.0, 2.0),) * 5)
    return MaskRCNN(
        HybridBackbone(use_transformer=use_transformer),
        num_classes=None,
        rpn_anchor_generator=anchors,
        box_predictor=FastRCNNPredictor(1024, num_classes),
        mask_roi_pool=MultiScaleRoIAlign(["0", "1", "2", "3"], 28, 2),
        mask_head=DualScaleMaskHead(256, dual=dual),
        mask_predictor=MaskRCNNPredictor(256, 256, num_classes),
        min_size=(640, 704, 768, 832, 896),
        max_size=1152,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        box_detections_per_img=200,
    )


def _remap_model3_labels(pred: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Remaps Model 3 label order (2=bud, 3=flower) to portal order (2=flower, 3=bud)."""
    labels = pred["labels"]
    if len(labels) == 0:
        return pred
    remapped = labels.clone()
    remapped[labels == 2] = 3
    remapped[labels == 3] = 2
    return {**pred, "labels": remapped}


_MODEL_CACHE: Dict[str, Any] = {}
_THRESH_CACHE: Dict[str, Dict[int, float]] = {}


def get_all_models_status() -> Dict[str, Any]:
    """Returns availability, loaded state, and device metadata for all registered models."""
    models_status = {}
    for key, spec in MODEL_SPECS.items():
        w_path = resolve_artifact_path(spec["env_weights"], spec["weights_filename"], spec.get("fallback_path"))
        c_path = resolve_artifact_path(spec["env_calib"], spec["calib_filename"], spec.get("calib_fallback_path"))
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
    w_path = resolve_artifact_path(spec["env_weights"], spec["weights_filename"], spec.get("fallback_path"))
    if w_path is None:
        raise FileNotFoundError(f"Weights '{spec['weights_filename']}' not found for {spec['display_name']}.")

    thresholds = dict(DEFAULT_THRESHOLDS[model_key])
    c_path = resolve_artifact_path(spec["env_calib"], spec["calib_filename"], spec.get("calib_fallback_path"))
    if c_path is not None:
        with open(c_path, "r", encoding="utf-8") as f:
            cal = json.load(f)
        for k, v in cal.get("optimal_thresholds", {}).items():
            thresholds[int(k)] = float(v)

    logger.info(f"Loading {spec['display_name']} from {w_path} on {DEVICE}...")
    if model_key == "model3":
        ck = torch.load(str(w_path), map_location=DEVICE, weights_only=False)
        cfg = ck.get("cfg", {"tr": True, "dual": True}) if isinstance(ck, dict) else {"tr": True, "dual": True}
        state = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        model = build_model3_convnext_hybrid(
            len(CLASS_NAMES),
            use_transformer=bool(cfg.get("tr", True)),
            dual=bool(cfg.get("dual", True)),
        )
        model.load_state_dict(state)
    else:
        model = build_model1_attn_deform_maskrcnn(len(CLASS_NAMES)) if model_key == "model1" else build_baseline_maskrcnn(len(CLASS_NAMES))
        model.load_state_dict(torch.load(str(w_path), map_location=DEVICE, weights_only=True))
    model.to(DEVICE)
    model.eval()

    _MODEL_CACHE[model_key] = model
    _THRESH_CACHE[model_key] = thresholds
    return model, thresholds


def _fuse_tta_predictions(p_orig: Dict[str, torch.Tensor], p_flip: Dict[str, torch.Tensor], img_w: int):
    """
    Fuses Original + Horizontally-Flipped detections:
    - Matching same-class predictions (Box IoU >= 0.45) get consensus score boost (+0.07 over max) & averaged masks/boxes.
    - Unmatched single-view predictions are slightly damped (* 0.90) to suppress view-specific ghost false positives.
    """
    b1 = p_orig["boxes"].float().cpu()
    l1 = p_orig["labels"].cpu()
    s1 = p_orig["scores"].float().cpu()
    m1 = p_orig["masks"][:, 0].float().cpu() if len(p_orig["masks"]) > 0 else torch.zeros((0, TARGET_SIZE[1], TARGET_SIZE[0]))

    b2_raw = p_flip["boxes"].float().cpu()
    l2 = p_flip["labels"].cpu()
    s2 = p_flip["scores"].float().cpu()
    m2_raw = p_flip["masks"][:, 0].float().cpu() if len(p_flip["masks"]) > 0 else torch.zeros((0, TARGET_SIZE[1], TARGET_SIZE[0]))

    b2 = b2_raw.clone()
    if len(b2) > 0:
        b2[:, 0] = img_w - b2_raw[:, 2]
        b2[:, 2] = img_w - b2_raw[:, 0]
    m2 = torch.flip(m2_raw, dims=[2]) if len(m2_raw) > 0 else m2_raw

    # Pre-filter noisy micro proposals < 0.15 before matching
    k1 = s1 >= 0.15
    k2 = s2 >= 0.15
    b1, l1, s1, m1 = b1[k1], l1[k1], s1[k1], m1[k1]
    b2, l2, s2, m2 = b2[k2], l2[k2], s2[k2], m2[k2]

    if len(s1) == 0 and len(s2) == 0:
        return b1, l1, s1, m1
    if len(s1) == 0:
        return b2, l2, s2 * 0.90, m2
    if len(s2) == 0:
        return b1, l1, s1 * 0.90, m1

    ious = ops.box_iou(b1, b2)
    same_cls = l1[:, None] == l2[None, :]
    ious = ious * same_cls.float()

    used_2 = set()
    out_boxes, out_labels, out_scores, out_masks = [], [], [], []

    for i in range(len(s1)):
        row = ious[i]
        best_j = int(torch.argmax(row).item())
        best_iou = float(row[best_j].item())
        if best_iou >= 0.45 and best_j not in used_2:
            used_2.add(best_j)
            w_sum = float(s1[i] + s2[best_j]) + 1e-6
            w1, w2 = float(s1[i]) / w_sum, float(s2[best_j]) / w_sum
            out_boxes.append(w1 * b1[i] + w2 * b2[best_j])
            out_masks.append(w1 * m1[i] + w2 * m2[best_j])
            out_labels.append(l1[i])
            consensus_score = min(0.99, max(float(s1[i]), float(s2[best_j])) + 0.07)
            out_scores.append(torch.tensor(consensus_score, dtype=torch.float32))
        else:
            out_boxes.append(b1[i])
            out_masks.append(m1[i])
            out_labels.append(l1[i])
            out_scores.append(s1[i] * 0.90)

    for j in range(len(s2)):
        if j not in used_2:
            out_boxes.append(b2[j])
            out_masks.append(m2[j])
            out_labels.append(l2[j])
            out_scores.append(s2[j] * 0.90)

    return (
        torch.stack(out_boxes),
        torch.stack(out_labels),
        torch.stack(out_scores),
        torch.stack(out_masks),
    )


def _smart_two_tier_nms(boxes: torch.Tensor, labels: torch.Tensor, scores: torch.Tensor, masks_prob: torch.Tensor):
    """
    Tier 0: Drops hollow/degenerate masks (mask_area < 64 px or fill_ratio < 0.08 of bounding box).
    Tier 1: Per-class box NMS (IoU=0.45) removes duplicate same-class detections.
    Tier 2: Mask-aware suppression removes competing reproductive labels (or duplicate same-class spans)
            when pixel masks overlap heavily, without suppressing background leaves behind pods.
    """
    if len(scores) == 0:
        return torch.empty((0,), dtype=torch.long)

    raw_bins = (masks_prob >= 0.5).float()
    mask_areas = raw_bins.reshape(len(scores), -1).sum(dim=1)
    box_areas = (boxes[:, 2] - boxes[:, 0]).clamp(min=1.0) * (boxes[:, 3] - boxes[:, 1]).clamp(min=1.0)
    fill_ratios = mask_areas / box_areas
    valid_mask = torch.where((mask_areas >= 64.0) & (fill_ratios >= 0.08))[0]
    if len(valid_mask) == 0:
        return torch.empty((0,), dtype=torch.long)

    boxes = boxes[valid_mask]
    labels = labels[valid_mask]
    scores = scores[valid_mask]
    masks_prob = masks_prob[valid_mask]

    keep_per_class = ops.batched_nms(boxes, scores, labels, iou_threshold=0.45)
    boxes = boxes[keep_per_class]
    labels = labels[keep_per_class]
    scores = scores[keep_per_class]
    masks_bin = (masks_prob[keep_per_class] >= 0.5).float().reshape(len(keep_per_class), -1)

    # Prioritize confident reproductive organs (>=0.65) over duplicate leaf masks on the same organ
    sort_priority = torch.where((labels != 1) & (scores >= 0.65), scores + 0.25, scores)
    order = torch.argsort(sort_priority, descending=True)
    accepted: List[int] = []

    for idx_t in order:
        idx = int(idx_t.item())
        cur_lbl = int(labels[idx].item())
        cur_mask = masks_bin[idx]
        cur_area = float(cur_mask.sum().item())

        suppressed = False
        for prev in accepted:
            prev_lbl = int(labels[prev].item())
            prev_mask = masks_bin[prev]
            inter = float((cur_mask * prev_mask).sum().item())
            union = cur_area + float(prev_mask.sum().item()) - inter + 1e-6
            mask_iou = inter / union
            min_cover = inter / max(min(cur_area, float(prev_mask.sum().item())), 1e-6)

            if cur_lbl == prev_lbl and (mask_iou >= 0.35 or min_cover >= 0.55):
                suppressed = True
                break
            both_repro = (cur_lbl != 1) and (prev_lbl != 1)
            if both_repro and (mask_iou >= 0.40 or min_cover >= 0.65):
                suppressed = True
                break
            if (cur_lbl == 1 or prev_lbl == 1) and mask_iou >= 0.55:
                suppressed = True
                break

        if not suppressed:
            accepted.append(idx)

    return valid_mask[keep_per_class[torch.tensor(accepted, dtype=torch.long)]]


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
    conf_mode: str = "tta_field",
    conf_override: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Runs Model 1 or Baseline on an HSIE image with optional batched Horizontal-Flip TTA
    and Smart Two-Tier NMS (preserving background leaves behind foreground pods/flowers).
    """
    model, calib_thresholds = get_loaded_model(model_key)
    t0 = time.perf_counter()

    orig_h, orig_w = hsie_bgr.shape[:2]
    hsie_rgb = cv2.cvtColor(hsie_bgr, cv2.COLOR_BGR2RGB)
    pil_resized = Image.fromarray(hsie_rgb).resize(TARGET_SIZE, Image.BILINEAR)
    t_orig = F_tv.to_tensor(pil_resized).to(DEVICE)

    use_tta = conf_mode in ("tta_field", "high_recall") or (conf_override is not None and conf_mode != "calibrated")
    use_amp = DEVICE.startswith("cuda") and torch.cuda.is_available()

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=use_amp):
            if use_tta:
                t_flip = torch.flip(t_orig, dims=[2])
                preds_list = model([t_orig, t_flip])
                if model_key == "model3":
                    preds_list = [_remap_model3_labels(p) for p in preds_list]
                boxes, labels, scores, masks_prob = _fuse_tta_predictions(preds_list[0], preds_list[1], TARGET_SIZE[0])
            else:
                p0 = model([t_orig])[0]
                if model_key == "model3":
                    p0 = _remap_model3_labels(p0)
                boxes = p0["boxes"].float().cpu()
                labels = p0["labels"].cpu()
                scores = p0["scores"].float().cpu()
                masks_prob = p0["masks"][:, 0].float().cpu() if len(p0["masks"]) > 0 else torch.zeros((0, TARGET_SIZE[1], TARGET_SIZE[0]))

    if conf_override is not None:
        active_thresh = {c: float(conf_override) for c in range(1, 7)}
    elif conf_mode == "high_recall":
        active_thresh = HIGH_RECALL_THRESHOLDS
    elif conf_mode == "tta_field":
        active_thresh = FIELD_RECALL_THRESHOLDS
    else:
        active_thresh = calib_thresholds

    keep_indices = [
        i for i in range(len(scores))
        if float(scores[i].item()) >= active_thresh.get(int(labels[i].item()), 0.50)
    ]

    if keep_indices:
        fb, fl, fs, fm = boxes[keep_indices], labels[keep_indices], scores[keep_indices], masks_prob[keep_indices]
        final_idx = _smart_two_tier_nms(fb, fl, fs, fm)
        final_boxes = fb[final_idx].numpy()
        final_labels = fl[final_idx].numpy()
        final_scores = fs[final_idx].numpy()
        final_masks = (fm[final_idx].numpy() >= 0.5).astype(np.uint8)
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
        "tta_used": use_tta,
        "conf_mode": conf_mode,
        "model_key": model_key,
        "model_display_name": MODEL_SPECS[model_key]["display_name"],
    }
