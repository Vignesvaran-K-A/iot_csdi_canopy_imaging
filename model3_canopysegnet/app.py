"""Canopy organ detector: upload an HSIE image or a raw photo, get the organs outlined, named and counted."""
import os, sys
import cv2
import gradio as gr
import numpy as np
import torch
from torchvision.ops import nms

import canopyseg as cs

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.environ.get("CANOPY_MODEL", os.path.join(HERE, "best.pt"))
NAMES = ["Leaf", "Flower", "Bud", "Pre-mature pod", "Mature pod", "Post-mature pod"]
COLORS = [(46, 204, 64), (255, 105, 200), (255, 214, 0), (0, 190, 255), (255, 128, 0), (235, 45, 45)]   # RGB
LOWEST, SHOW_LONG = 0.30, 1600
MODEL, META = cs.load_model(MODEL_PATH)
DEV = next(MODEL.parameters()).device
_depth = None


# ---------- raw photo -> HSIE (same steps as canopy_dl_testing_portal/backend/hsie.py) ----------
def depth_map(bgr):
    """Depth Anything V2, scaled to 0-255 (near = bright)."""
    global _depth
    if _depth is None:
        from transformers import pipeline
        _depth = pipeline("depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf",
                          device=0 if DEV.type == "cuda" else -1)
    from PIL import Image
    d = _depth(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))["predicted_depth"]
    d = d.squeeze().float().cpu().numpy()
    d = (d - d.min()) / (d.max() - d.min() + 1e-6) * 255
    return cv2.resize(d, (bgr.shape[1], bgr.shape[0]), interpolation=cv2.INTER_LINEAR).clip(0, 255).astype(np.uint8)


def hue_saturation(bgr):
    b, g, r = [c.astype(np.float32) / 255 for c in cv2.split(bgr)]
    num, den = 0.5 * ((r - g) + (r - b)), np.sqrt((r - g) ** 2 + (r - b) * (g - b)) + 1e-6
    h = np.arccos(np.clip(num / den, -1, 1))
    h = np.where(b > g, 2 * np.pi - h, h) / (2 * np.pi)
    s = 1 - 3 * np.minimum(np.minimum(r, g), b) / (r + g + b + 1e-6)
    return (h * 255).astype(np.uint8), (s.clip(0, 1) * 255).astype(np.uint8)


def raw_to_hsie(bgr):
    h, s = hue_saturation(bgr)
    return cv2.merge([h, s, depth_map(bgr)])          # same order as the training files: H, S, Depth


# ---------- detection ----------
def shrink(img, long):
    k = min(1.0, long / max(img.shape[:2]))
    return img if k == 1 else cv2.resize(img, (round(img.shape[1] * k), round(img.shape[0] * k)), interpolation=cv2.INTER_AREA)


def find_organs(hsie):
    """Boxes and masks in the pixels of `hsie`, prepared exactly as in training."""
    base = META["base"]
    im, kx, ky = cs.letterbox(hsie, (base, base * 3 // 4))
    x = torch.from_numpy(im).permute(2, 0, 1)[None].to(DEV)
    b, s, c, m = cs.detect(MODEL, x, thr=LOWEST)
    k = nms(b, s, 0.6)
    b, s, c, m = [t[k].float().cpu().numpy() for t in (b, s, c, m)]
    H, W = hsie.shape[:2]
    out = []
    for bb, sc, cl, lg in zip(b, s, c, m):
        M = np.array([[kx / 4, 0, .5 * kx / 4 - .5], [0, ky / 4, .5 * ky / 4 - .5]], np.float32)
        full = cv2.warpAffine(lg, M, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE) > 0
        ex, ey = 0.1 * (bb[2] - bb[0]), 0.1 * (bb[3] - bb[1])      # masks were trained inside a 10% larger box
        x0, y0, x1, y1 = [int(round(v)) for v in ((bb[0] - ex) / kx, (bb[1] - ey) / ky, (bb[2] + ex) / kx, (bb[3] + ey) / ky)]
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        keep = np.zeros((H, W), bool)
        keep[y0:y1, x0:x1] = full[y0:y1, x0:x1]
        if keep.any():
            out.append(dict(box=(x0, y0, x1, y1), score=float(sc), cls=int(cl), mask=keep))
    return out


def paint(rgb, dets, conf):
    vis = rgb.copy()
    dets = sorted((d for d in dets if d["score"] >= conf), key=lambda d: -d["mask"].sum())
    t = max(2, round(max(vis.shape[:2]) / 500))
    for d in dets:
        col = np.array(COLORS[d["cls"]], np.float32)
        vis[d["mask"]] = (0.65 * vis[d["mask"]] + 0.35 * col).astype(np.uint8)
        cont, _ = cv2.findContours(d["mask"].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cont, -1, COLORS[d["cls"]], t, cv2.LINE_AA)
    fs, taken = max(vis.shape[:2]) / 2100, []
    for d in sorted(dets, key=lambda d: -d["score"]):
        txt = f"{NAMES[d['cls']]} {d['score'] * 100:.0f}%"
        (w, h), base = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, fs, max(1, t // 2))
        x = min(max(0, d["box"][0]), vis.shape[1] - w - 8)
        y = max(h + 8, d["box"][1])
        for _ in range(40):                          # move the name down until it covers no other name
            if not any(x < X1 and x + w + 8 > X0 and y - h - 8 < Y1 and y + base > Y0 for X0, Y0, X1, Y1 in taken):
                break
            y += h // 2 + 4
        y = min(y, vis.shape[0] - base - 1)
        taken.append((x, y - h - 8, x + w + 8, y + base))
        cv2.rectangle(vis, (x, y - h - 8), (x + w + 8, y + base), COLORS[d["cls"]], -1)
        cv2.putText(vis, txt, (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), max(1, t // 2), cv2.LINE_AA)
    n = [sum(d["cls"] == c for d in dets) for c in range(6)]
    rows = [[NAMES[c], n[c]] for c in range(6)] + [["Total", sum(n)]]
    return vis, rows


def analyse(path, kind, conf):
    if not path:
        raise gr.Error("Upload an image first.")
    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise gr.Error("This file can't be read as an image. Use PNG or JPG.")
    is_hsie = kind == "HSIE image" or (kind == "Detect from file name" and "hsie" in os.path.basename(path).lower())
    small = shrink(img, cs.CACHE_LONG)
    hsie = small if is_hsie else shrink(raw_to_hsie(img), cs.CACHE_LONG)      # convert at full size, then shrink, as in the dataset
    dets = find_organs(hsie)
    show = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
    vis, rows = paint(show, dets, conf)
    note = "Read as an HSIE image." if is_hsie else \
        "Read as a raw photo and converted to HSIE first."
    return vis, rows, note, cv2.cvtColor(hsie, cv2.COLOR_BGR2RGB), (show, dets)


def repaint(state, conf):
    if not state:
        return gr.skip(), gr.skip()
    return paint(*state, conf)


with gr.Blocks(title="Canopy organ detector") as demo:
    gr.Markdown("# Canopy organ detector\nUpload an HSIE image or a raw canopy photo. The model marks each leaf, flower, bud and pod.")
    state = gr.State()
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(type="filepath", label="Your image", sources=["upload"])
            kind = gr.Radio(["Detect from file name", "HSIE image", "Raw photo"], value="Detect from file name", label="Image type",
                            info="A name containing 'hsie' is read as an HSIE image. Everything else is read as a raw photo.")
            conf = gr.Slider(LOWEST, 0.9, value=0.55, step=0.05, label="Minimum confidence",
                             info="Lower it to see more organs, with more mistakes.")
            go = gr.Button("Find organs", variant="primary")
        with gr.Column(scale=2):
            out = gr.Image(label="Result", format="png")
            note = gr.Markdown()
            table = gr.Dataframe(headers=["Organ", "Count"], label="Count", interactive=False)
    with gr.Accordion("HSIE image given to the model", open=False):
        conv = gr.Image(show_label=False, format="png")
    go.click(analyse, [inp, kind, conf], [out, table, note, conv, state])
    conf.release(repaint, [state, conf], [out, table])

if __name__ == "__main__":
    demo.launch(share="--share" in sys.argv, inbrowser="--share" not in sys.argv)
