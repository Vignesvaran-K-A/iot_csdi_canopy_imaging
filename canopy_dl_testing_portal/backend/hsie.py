import logging
from typing import Dict, Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from .config import DEPTH_MODEL_ID, DEVICE

logger = logging.getLogger("dl_portal_hsie")

_depth_processor = None
_depth_model = None


def get_depth_model():
    """Lazy-loads Depth Anything V2 Small for single-image HSIE preprocessing."""
    global _depth_processor, _depth_model
    if _depth_processor is None or _depth_model is None:
        logger.info(f"Loading Depth Anything V2 ({DEPTH_MODEL_ID}) on {DEVICE}...")
        _depth_processor = AutoImageProcessor.from_pretrained(DEPTH_MODEL_ID)
        _depth_model = AutoModelForDepthEstimation.from_pretrained(DEPTH_MODEL_ID).to(DEVICE)
        _depth_model.eval()
        logger.info("Depth Anything V2 ready.")
    return _depth_processor, _depth_model


def rgb_to_hsi(image_bgr: np.ndarray):
    """Converts BGR uint8 image into HSI merged channels + individual H, S, I uint8 planes."""
    img = image_bgr.astype(np.float32) / 255.0
    b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]

    intensity = (r + g + b) / 3.0
    min_rgb = np.minimum(np.minimum(r, g), b)
    sat = np.zeros_like(intensity)
    non_zero = intensity > 1e-6
    sat[non_zero] = 1.0 - (min_rgb[non_zero] / intensity[non_zero])

    num = 0.5 * ((r - g) + (r - b))
    den = np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-6
    theta = np.arccos(np.clip(num / den, -1.0, 1.0))

    hue = np.zeros_like(intensity)
    hue[b <= g] = theta[b <= g]
    hue[b > g] = 2.0 * np.pi - theta[b > g]
    hue = hue / (2.0 * np.pi)

    h_u8 = (hue * 255).astype(np.uint8)
    s_u8 = (sat * 255).astype(np.uint8)
    i_u8 = (intensity * 255).astype(np.uint8)
    return cv2.merge([h_u8, s_u8, i_u8]), h_u8, s_u8, i_u8


def check_plant_canopy_presence(
    raw_bgr: np.ndarray,
    min_hsv_ratio: float = 0.09,
    min_exg_ratio: float = 0.14,
) -> Dict[str, Any]:
    """
    Fast (<3 ms) Excess-Green + HSV vegetation presence gate on raw RGB frames
    to prevent closed-world plant-organ false detections on non-plant/indoor scenes.
    """
    small = cv2.resize(raw_bgr, (320, 240), interpolation=cv2.INTER_AREA)
    img_f = small.astype(np.float32) / 255.0
    b, g, r = img_f[:, :, 0], img_f[:, :, 1], img_f[:, :, 2]

    exg = 2.0 * g - r - b
    exg_ratio = float((exg > 0.05).mean())

    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    hsv_veg_ratio = float(((h >= 22) & (h <= 95) & (s >= 35) & (v >= 25)).mean())

    is_canopy = (hsv_veg_ratio >= min_hsv_ratio) and (exg_ratio >= min_exg_ratio)
    return {
        "is_canopy": bool(is_canopy),
        "hsv_veg_pct": round(hsv_veg_ratio * 100.0, 1),
        "exg_pct": round(exg_ratio * 100.0, 1),
        "reason": (
            "Plant canopy vegetation detected."
            if is_canopy
            else f"No plant canopy detected (HSV Veg {hsv_veg_ratio*100:.1f}% < {min_hsv_ratio*100:.0f}% or ExG {exg_ratio*100:.1f}% < {min_exg_ratio*100:.0f}%)."
        ),
    }


def generate_hsie_outputs(raw_bgr: np.ndarray) -> Dict[str, Any]:
    """Runs Depth Anything V2 + RGB->HSI + HSIE fusion [H, S, Depth] on a BGR image."""
    processor, depth_model = get_depth_model()
    h, w = raw_bgr.shape[:2]
    pil_img = Image.fromarray(cv2.cvtColor(raw_bgr, cv2.COLOR_BGR2RGB))

    inputs = processor(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        predicted_depth = depth_model(**inputs).predicted_depth

    depth_map = torch.nn.functional.interpolate(
        predicted_depth.unsqueeze(1),
        size=(h, w),
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()

    depth_norm = cv2.normalize(depth_map, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    hsi_img, h_u8, s_u8, _ = rgb_to_hsi(raw_bgr)
    hsie_img = cv2.merge([h_u8, s_u8, depth_norm])
    return {
        "width": w,
        "height": h,
        "hsie_bgr": hsie_img,
        "depth_u8": depth_norm,
        "hsi_bgr": hsi_img,
    }
