"""
Exports Model 2 (Attention-Deformable Mask R-CNN) predictions on a split of the common
manifest as a COCO-results JSON in ORIGINAL image pixel coordinates, for common/eval_harness.py.
Also writes <out>_speed.json with params, GFLOPs, latency and FPS.

Usage:
  python export_coco_predictions.py --arch attn_deform_maskrcnn \
      --weights runs/model2_seed42/canopy_model2_attn_deform_maskrcnn.pth \
      --manifest runs/model2_seed42/canopy_model2_attn_deform_maskrcnn_split_manifest.json \
      --split test --out runs/model2_seed42/predictions_test.json
"""
import argparse
import json
import os
import time

import cv2
import numpy as np
import torch
import torchvision.transforms.functional as F
from pycocotools import mask as mask_utils
from tqdm import tqdm

from dataset import CanopyDataset
from model import get_attention_deformable_maskrcnn, get_instance_segmentation_model, configure_input_size


def count_gflops(model, device, target_size):
    """Forward-pass GFLOPs at the network input size (None if the counter cannot trace the model)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
        x = torch.zeros(3, target_size[1], target_size[0], device=device)
        with torch.no_grad(), FlopCounterMode(display=False) as fc:
            model([x])
        return round(fc.get_total_flops() / 1e9, 1)
    except Exception as e:  # pragma: no cover - depends on torch version
        print(f"GFLOPs counter unavailable ({type(e).__name__}); leaving it empty.")
        return None


def mask_to_original_rle(soft_mask, box_t, sx, sy, w0, h0, thr=0.5):
    """Upsamples a soft mask (network resolution) to the original image only inside its box, then RLE-encodes."""
    ht, wt = soft_mask.shape
    x1, y1, x2, y2 = box_t
    pad = 2
    cx1, cy1 = max(int(np.floor(x1)) - pad, 0), max(int(np.floor(y1)) - pad, 0)
    cx2, cy2 = min(int(np.ceil(x2)) + pad, wt), min(int(np.ceil(y2)) + pad, ht)
    full = np.zeros((h0, w0), dtype=np.uint8)
    if cx2 > cx1 and cy2 > cy1:
        ox1, oy1 = int(round(cx1 * sx)), int(round(cy1 * sy))
        ox2, oy2 = min(int(round(cx2 * sx)), w0), min(int(round(cy2 * sy)), h0)
        if ox2 > ox1 and oy2 > oy1:
            crop = soft_mask[cy1:cy2, cx1:cx2].astype(np.float32)
            up = cv2.resize(crop, (ox2 - ox1, oy2 - oy1), interpolation=cv2.INTER_LINEAR)
            full[oy1:oy2, ox1:ox2] = (up >= thr).astype(np.uint8)
    rle = mask_utils.encode(np.asfortranarray(full))
    rle["counts"] = rle["counts"].decode("ascii")
    return rle


def main():
    ap = argparse.ArgumentParser(description="Export Model 2 predictions to COCO-results JSON (original resolution).")
    ap.add_argument("--arch", default="attn_deform_maskrcnn", choices=["attn_deform_maskrcnn", "baseline_maskrcnn"])
    ap.add_argument("--weights", required=True)
    ap.add_argument("--manifest", required=True, help="*_split_manifest.json written by train.py")
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--out", required=True, help="Output predictions JSON path")
    ap.add_argument("--score-thresh", type=float, default=0.001, help="Keep detections above this score (COCO-style low threshold)")
    ap.add_argument("--max-dets", type=int, default=100, help="Max detections per image (COCO maxDets)")
    ap.add_argument("--data-root", default=".")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with open(args.manifest, "r", encoding="utf-8") as f:
        manifest = json.load(f)
    target_size = tuple(manifest.get("target_size") or (1024, 768))
    dataset = CanopyDataset(xml_source=manifest["xml_files"], image_root_dir=os.path.abspath(args.data_root),
                            target_size=target_size, image_dir=manifest.get("img_dir"))
    indices = manifest[f"{args.split}_indices"]

    model = (get_attention_deformable_maskrcnn(num_classes=7, pretrained=False) if args.arch == "attn_deform_maskrcnn"
             else get_instance_segmentation_model(num_classes=7))
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    if manifest.get("target_size"):
        configure_input_size(model, target_size)
    model.roi_heads.score_thresh = args.score_thresh
    model.roi_heads.detections_per_img = args.max_dets
    model.to(device).eval()

    params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    gflops = count_gflops(model, device, target_size)

    preds, latencies = [], []
    with torch.no_grad():
        # warm-up so cuDNN autotuning is not counted in latency
        if indices:
            img0, _ = dataset[indices[0]]
            x0 = F.to_tensor(img0).to(device)
            for _ in range(3):
                model([x0])
        for idx in tqdm(indices, desc=f"Exporting {args.split}"):
            img_pil, _ = dataset[idx]
            node = dataset.images[idx]
            raw_name = node.attrib["name"].replace("\\", "/")
            w0, h0 = int(node.attrib["width"]), int(node.attrib["height"])
            sx, sy = w0 / target_size[0], h0 / target_size[1]
            x = F.to_tensor(img_pil).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            out = model([x])[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies.append((time.perf_counter() - t0) * 1000.0)

            boxes = out["boxes"].cpu().numpy()
            labels = out["labels"].cpu().numpy()
            scores = out["scores"].cpu().numpy()
            masks = out["masks"].squeeze(1).cpu().numpy() if len(out["masks"]) else np.zeros((0, target_size[1], target_size[0]))
            for b, l, s, m in zip(boxes, labels, scores, masks):
                if int(l) < 1 or int(l) > 6:
                    continue
                x1, y1, x2, y2 = float(b[0]) * sx, float(b[1]) * sy, float(b[2]) * sx, float(b[3]) * sy
                preds.append({
                    "image_name": raw_name,
                    "category_id": int(l),            # Model 2 ids already follow the canonical order
                    "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                    "score": round(float(s), 5),
                    "segmentation": mask_to_original_rle(m, b, sx, sy, w0, h0),
                })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(preds, f)
    lat = float(np.mean(latencies)) if latencies else 0.0
    speed = {
        "model": args.arch, "params_m": params_m, "gflops": gflops,
        "input_size": list(target_size), "latency_ms": round(lat, 1),
        "fps": round(1000.0 / lat, 2) if lat else None,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "split": args.split, "images": len(indices),
    }
    speed_path = os.path.splitext(args.out)[0] + "_speed.json"
    with open(speed_path, "w", encoding="utf-8") as f:
        json.dump(speed, f, indent=2)
    print(f"Saved {len(preds)} predictions for {len(indices)} images -> {args.out}")
    print(f"Saved speed info -> {speed_path}: {speed}")


if __name__ == "__main__":
    main()
