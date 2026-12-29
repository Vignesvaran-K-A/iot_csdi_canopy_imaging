"""
Web page: upload an okra photo and get the organs, CSDI and harvest status from the frozen Model 2.

    pip install gradio
    python harvest/app.py --weights canopy_model2_attn_deform_maskrcnn.pth

An HSIE photo is used as it is. A normal photo is first converted with Depth Anything V2 (downloaded on first use).
"""
import argparse, sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch
from PIL import Image
from pycocotools import mask as MU

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as P                            # also makes the project's shared folders importable
import csdi_formula as F
import harvest as H
import eval_harness as eh

COLOURS = {"leaf": (34, 197, 94), "flower": (236, 72, 153), "bud": (234, 179, 8), "pre_mature_pod": (249, 115, 22),
           "mature_pod": (239, 68, 68), "post_mature_pod": (168, 85, 247)}
_depth = None


def to_hsie(photo):
    """Same conversion as automated_image_processing_pipeline: hue, saturation, and depth in place of intensity."""
    global _depth
    if _depth is None:
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        name = "depth-anything/Depth-Anything-V2-Small-hf"
        _depth = AutoImageProcessor.from_pretrained(name), AutoModelForDepthEstimation.from_pretrained(name).to(P.DEVICE).eval()
    processor, model = _depth
    with torch.no_grad():
        depth = model(**processor(images=photo, return_tensors="pt").to(P.DEVICE)).predicted_depth
    depth = torch.nn.functional.interpolate(depth.unsqueeze(1), size=photo.size[::-1], mode="bicubic", align_corners=False)
    depth = cv2.normalize(depth.squeeze().cpu().numpy(), None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    rgb = np.asarray(photo, np.float32) / 255
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mean, low = rgb.sum(2) / 3, rgb.min(2)
    sat = np.where(mean > 1e-6, 1 - low / np.maximum(mean, 1e-6), 0)
    angle = np.arccos(np.clip(0.5 * ((r - g) + (r - b)) / (np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-6), -1, 1))
    hue = np.where(b <= g, angle, 2 * np.pi - angle) / (2 * np.pi)
    h, s = (hue * 255).astype(np.uint8), (sat * 255).astype(np.uint8)
    return Image.fromarray(np.dstack([depth, s, h]))         # the dataset files store B = hue, G = saturation, R = depth


def analyse(photo, kind):
    if photo is None:
        raise gr.Error("Upload a photo first.")
    photo = photo.convert("RGB")
    hsie = photo if kind == "HSIE photo" else to_hsie(photo)
    raw = [{**p, "image_id": 0} for p in P.predict(MODEL, hsie, "photo")]
    organs = H.clean(raw)
    row = H.count_organs([{"id": 0}], organs).loc[0]

    view = np.asarray(photo).copy()
    paint, line = view.copy(), max(2, view.shape[1] // 400)
    for o in organs:
        name = eh.CLASS_ORDER[o["category_id"] - 1]
        mask = MU.decode(o["segmentation"]).astype(np.uint8)
        paint[mask > 0] = COLOURS[name]
        edges, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, edges, -1, COLOURS[name], line)
        x, y = int(o["bbox"][0]), int(max(o["bbox"][1], 14 * line))
        cv2.putText(view, name.replace("_", " "), (x, y), cv2.FONT_HERSHEY_SIMPLEX, line / 2.5, COLOURS[name], line, cv2.LINE_AA)
    view = cv2.addWeighted(paint, 0.3, view, 0.7, 0)

    text = f"## {H.photo_status(row)}\n{H.message(row)}\n\n**CSDI:** {F.csdi_percent(raw, *photo.size):.2f}%"
    if H.photo_status(row) == "Harvest due" and not row["mature_pod"]:
        text += "\n\nOnly post-mature pods were found. Model 2 often confuses them with mature pods, so check by eye."
    table = [[c.replace("_", " "), int(row[c]), H.STATUS[c] if row[c] else "None found"] for c in H.ORGANS]
    return Image.fromarray(view), text, table


def page():
    with gr.Blocks(title="Okra harvest status") as demo:
        gr.Markdown("# Okra harvest status\nUpload a photo. Model 2 marks the organs and the page shows CSDI and the harvest status.")
        with gr.Row():
            with gr.Column():
                photo = gr.Image(type="pil", label="Photo")
                kind = gr.Radio(["HSIE photo", "Normal photo"], value="HSIE photo", label="Type of photo")
                button = gr.Button("Check harvest status", variant="primary")
            with gr.Column():
                view, text = gr.Image(label="Organs found"), gr.Markdown()
                table = gr.Dataframe(headers=["Organ", "Number", "Status"], interactive=False)
        button.click(analyse, [photo, kind], [view, text, table])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--share", action="store_true", help="also make a temporary public link")
    args = ap.parse_args()
    MODEL = P.load_model(args.weights)
    page().launch(share=args.share)
