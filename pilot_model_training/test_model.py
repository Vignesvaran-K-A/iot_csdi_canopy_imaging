import os
import sys
import csv
import glob
import json
import time
import zipfile
import argparse
from io import BytesIO
from collections import defaultdict

import cv2
import numpy as np
import torch
import torchvision.ops as ops
import torchvision.transforms.functional as F
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset import CanopyDataset
from model import get_instance_segmentation_model, get_attention_deformable_maskrcnn, configure_input_size

CLASS_NAMES = [
    "background",
    "leaf",
    "flower",
    "bud",
    "pre_mature_pod",
    "mature_pod",
    "post_mature_pod",
]
NUM_CLASSES = 7

# Deployed post-processing thresholds from predict.py
DEPLOYED_THRESHOLDS = {
    1: 0.70,  # leaf
    2: 0.50,  # flower
    3: 0.50,  # bud
    4: 0.50,  # pre_mature_pod
    5: 0.50,  # mature_pod
    6: 0.50,  # post_mature_pod
}

COLORS_BGR = [
    (0, 0, 0),
    (0, 220, 0),
    (255, 0, 255),
    (0, 255, 255),
    (255, 140, 0),
    (0, 0, 255),
    (180, 0, 180),
]

DEFAULT_TEST_XMLS = [
    os.path.join("dataset_day_1", "annotated_day_01", "annotations_day_01.xml"),
    os.path.join("dataset_day_05.1", "annotated_dataset_5.1", "annotations_day_5.1.xml"),
    os.path.join("dataset_day_9", "annotated_dataset_9 (2)", "annotations_day_09.xml"),
]


def resolve_project_root():
    """Detects project root from repo checkout, code/, or local D:\\canopy_project workspace."""
    for candidate in (".", "..", r"D:\canopy_project"):
        if os.path.exists(os.path.join(candidate, "dataset_processed")):
            return os.path.abspath(candidate)
    return os.path.abspath(".")


def box_iou_np(b1, b2):
    """Computes pairwise box IoU between [N, 4] and [M, 4] float arrays."""
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float32)
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    a1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(b1[:, 3] - b1[:, 1], 0.0)
    a2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(b2[:, 3] - b2[:, 1], 0.0)
    union = a1[:, None] + a2[None, :] - inter
    return inter / (union + 1e-6)


def mask_iou_and_dice_np(m1, m2):
    """Computes pairwise mask IoU and Dice between boolean/uint8 [N, H, W] and [M, H, W] masks."""
    if len(m1) == 0 or len(m2) == 0:
        return (
            np.zeros((len(m1), len(m2)), dtype=np.float32),
            np.zeros((len(m1), len(m2)), dtype=np.float32),
        )
    f1 = m1.reshape(len(m1), -1).astype(np.float32)
    f2 = m2.reshape(len(m2), -1).astype(np.float32)
    inter = f1 @ f2.T
    s1 = f1.sum(axis=1)[:, None]
    s2 = f2.sum(axis=1)[None, :]
    union = s1 + s2 - inter
    iou = inter / (union + 1e-6)
    dice = (2.0 * inter) / (s1 + s2 + 1e-6)
    return iou, dice


def apply_filter_mode(pred_record, mode="raw", conf_thresh=0.50, class_thresholds=None, nms_iou=0.35):
    """Applies either raw thresholding or deployed class-adaptive + class-agnostic NMS filtering."""
    boxes = pred_record["boxes"]
    labels = pred_record["labels"]
    scores = pred_record["scores"]
    masks = pred_record["masks"]

    if len(scores) == 0:
        return boxes, labels, scores, masks

    if mode == "raw":
        keep = scores >= conf_thresh
        return boxes[keep], labels[keep], scores[keep], masks[keep]

    thresholds = class_thresholds or DEPLOYED_THRESHOLDS
    keep_idx = [i for i in range(len(scores)) if scores[i] >= thresholds.get(int(labels[i]), conf_thresh)]
    if not keep_idx:
        return boxes[:0], labels[:0], scores[:0], masks[:0]

    fb = boxes[keep_idx]
    fl = labels[keep_idx]
    fs = scores[keep_idx]
    fm = masks[keep_idx]

    nms_keep = ops.nms(
        torch.from_numpy(fb).float(),
        torch.from_numpy(fs).float(),
        iou_threshold=nms_iou,
    ).numpy()
    return fb[nms_keep], fl[nms_keep], fs[nms_keep], fm[nms_keep]


def run_inference_cache(model, dataset, indices, device, target_size=(1024, 768), max_dets=100, mask_stride=1):
    """Runs single-pass inference on the specified dataset indices and caches GT, predictions, and latency.

    Memory guards (all predicted masks are kept in RAM for the whole split):
      max_dets    keep only the top-scoring detections per image (COCO maxDets = 100).
      mask_stride store GT and predicted masks subsampled by this factor (2 -> 1/4 of the RAM).
                  Used for the per-epoch validation check; the final test report keeps stride 1.
    """
    records = []
    latencies_ms = []
    with torch.no_grad():
        for idx in tqdm(indices, desc="Running inference"):
            img_pil, target = dataset[idx]
            meta = dataset.get_image_meta(idx)
            img_t = F.to_tensor(img_pil).unsqueeze(0).to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            preds = model(img_t)[0]
            if device.type == "cuda":
                torch.cuda.synchronize()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

            # torchvision returns detections sorted by score (descending), so [:k] keeps the best ones
            k = len(preds["scores"]) if not max_dets else min(len(preds["scores"]), int(max_dets))
            st = max(1, int(mask_stride))
            if k > 0:
                # threshold on the GPU before copying: avoids a large float32 array in RAM
                pred_masks = (preds["masks"][:k, 0, ::st, ::st] >= 0.5).to(torch.uint8).cpu().numpy()
            else:
                pred_masks = np.zeros((0, (target_size[1] + st - 1) // st, (target_size[0] + st - 1) // st), dtype=np.uint8)
            records.append({
                "idx": idx,
                "meta": meta,
                "gt_boxes": target["boxes"].cpu().numpy().astype(np.float32),
                "gt_labels": target["labels"].cpu().numpy().astype(np.int64),
                "gt_masks": np.ascontiguousarray(target["masks"].cpu().numpy().astype(np.uint8)[:, ::st, ::st]),
                "gt_areas": target["area"].cpu().numpy().astype(np.float32),
                "boxes": preds["boxes"][:k].cpu().numpy().astype(np.float32),
                "labels": preds["labels"][:k].cpu().numpy().astype(np.int64),
                "scores": preds["scores"][:k].cpu().numpy().astype(np.float32),
                "masks": np.ascontiguousarray(pred_masks),
                "latency_ms": latencies_ms[-1],
            })
    return records


def evaluate_detection_and_cm(records, mode="raw", conf_thresh=0.50, class_thresholds=None, iou_thresh=0.50, use_mask_iou=False):
    """
    Computes 7x7 confusion matrix (6 classes + Missed/Ghost FP) and per-class Precision/Recall/F1/Mask-IoU.
    Rows: 0..5 = GT classes 1..6, Row 6 = Background (Ghost FP).
    Cols: 0..5 = Pred classes 1..6, Col 6 = Missed (FN).
    """
    cm = np.zeros((7, 7), dtype=int)
    gt_counts = {c: 0 for c in range(1, 7)}
    tp_counts = {c: 0 for c in range(1, 7)}
    fp_counts = {c: 0 for c in range(1, 7)}
    fn_counts = {c: 0 for c in range(1, 7)}
    tp_mask_ious = defaultdict(list)
    tp_mask_dices = defaultdict(list)

    day_stats = defaultdict(lambda: {"images": 0, "gt": 0, "tp": 0, "fp": 0, "fn": 0, "mask_ious": []})
    scale_stats = {
        "small": {"gt": 0, "tp": 0, "fn": 0},
        "medium": {"gt": 0, "tp": 0, "fn": 0},
        "large": {"gt": 0, "tp": 0, "fn": 0},
    }

    flower_imgs_with_preds = 0
    flower_leaf_collisions = 0
    image_error_scores = []

    for rec in records:
        day = rec["meta"]["day_tag"]
        day_stats[day]["images"] += 1

        gt_boxes = rec["gt_boxes"]
        gt_labels = rec["gt_labels"]
        gt_masks = rec["gt_masks"]
        gt_areas = rec["gt_areas"]

        pb, pl, ps, pm = apply_filter_mode(rec, mode=mode, conf_thresh=conf_thresh, class_thresholds=class_thresholds)

        # Flower-Leaf cross-class collision diagnostic
        f_idx = np.where(pl == 2)[0]
        l_idx = np.where(pl == 1)[0]
        if len(f_idx) > 0:
            flower_imgs_with_preds += 1
            if len(l_idx) > 0 and (box_iou_np(pb[f_idx], pb[l_idx]) > 0.35).any():
                flower_leaf_collisions += 1

        for g_lbl, g_area in zip(gt_labels, gt_areas):
            gt_counts[int(g_lbl)] += 1
            day_stats[day]["gt"] += 1
            bucket = "small" if g_area < 1024 else ("medium" if g_area < 9216 else "large")
            scale_stats[bucket]["gt"] += 1

        if use_mask_iou:
            iou_mat, dice_mat = mask_iou_and_dice_np(gt_masks, pm)
        else:
            iou_mat = box_iou_np(gt_boxes, pb)
            _, dice_mat = mask_iou_and_dice_np(gt_masks, pm)
        mask_iou_mat, _ = mask_iou_and_dice_np(gt_masks, pm) if not use_mask_iou else (iou_mat, dice_mat)

        order = np.argsort(-ps)
        matched_gt = set()
        img_tp, img_fp, img_fn = 0, 0, 0

        for p_i in order:
            p_lbl = int(pl[p_i])
            if len(gt_boxes) == 0:
                cm[6, p_lbl - 1] += 1
                fp_counts[p_lbl] += 1
                day_stats[day]["fp"] += 1
                img_fp += 1
                continue

            best_iou, best_g = 0.0, -1
            for g_i in range(len(gt_boxes)):
                if g_i in matched_gt:
                    continue
                val = float(iou_mat[g_i, p_i])
                if val > best_iou:
                    best_iou = val
                    best_g = g_i

            if best_iou >= iou_thresh and best_g >= 0:
                matched_gt.add(best_g)
                g_lbl = int(gt_labels[best_g])
                cm[g_lbl - 1, p_lbl - 1] += 1
                if p_lbl == g_lbl:
                    tp_counts[g_lbl] += 1
                    day_stats[day]["tp"] += 1
                    img_tp += 1
                    miou = float(mask_iou_mat[best_g, p_i])
                    mdice = float(dice_mat[best_g, p_i])
                    tp_mask_ious[g_lbl].append(miou)
                    tp_mask_dices[g_lbl].append(mdice)
                    day_stats[day]["mask_ious"].append(miou)
                    g_area = float(gt_areas[best_g])
                    bucket = "small" if g_area < 1024 else ("medium" if g_area < 9216 else "large")
                    scale_stats[bucket]["tp"] += 1
                else:
                    fp_counts[p_lbl] += 1
                    fn_counts[g_lbl] += 1
                    day_stats[day]["fp"] += 1
                    day_stats[day]["fn"] += 1
                    img_fp += 1
                    img_fn += 1
                    g_area = float(gt_areas[best_g])
                    bucket = "small" if g_area < 1024 else ("medium" if g_area < 9216 else "large")
                    scale_stats[bucket]["fn"] += 1
            else:
                cm[6, p_lbl - 1] += 1
                fp_counts[p_lbl] += 1
                day_stats[day]["fp"] += 1
                img_fp += 1

        for g_i in range(len(gt_boxes)):
            if g_i not in matched_gt:
                g_lbl = int(gt_labels[g_i])
                cm[g_lbl - 1, 6] += 1
                fn_counts[g_lbl] += 1
                day_stats[day]["fn"] += 1
                img_fn += 1
                g_area = float(gt_areas[g_i])
                bucket = "small" if g_area < 1024 else ("medium" if g_area < 9216 else "large")
                scale_stats[bucket]["fn"] += 1

        image_error_scores.append({
            "idx": rec["idx"],
            "file_name": rec["meta"]["file_name"],
            "day_tag": day,
            "tp": img_tp,
            "fp": img_fp,
            "fn": img_fn,
            "errors": img_fp + img_fn,
        })

    per_class = {}
    for c in range(1, 7):
        tp = tp_counts[c]
        fp = fp_counts[c]
        fn = fn_counts[c]
        gt = gt_counts[c]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec_v = tp / gt if gt > 0 else 0.0
        f1 = (2 * prec * rec_v / (prec + rec_v)) if (prec + rec_v) > 0 else 0.0
        per_class[CLASS_NAMES[c]] = {
            "class_id": c,
            "gt_count": gt,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "precision": prec,
            "recall": rec_v,
            "f1": f1,
            "mean_mask_iou": float(np.mean(tp_mask_ious[c])) if tp_mask_ious[c] else 0.0,
            "mean_mask_dice": float(np.mean(tp_mask_dices[c])) if tp_mask_dices[c] else 0.0,
        }

    present_classes = [v for v in per_class.values() if v["gt_count"] > 0]
    total_gt = sum(v["gt_count"] for v in per_class.values())
    total_tp = sum(v["tp"] for v in per_class.values())
    total_fp = sum(v["fp"] for v in per_class.values())
    total_fn = sum(v["fn"] for v in per_class.values())

    micro_prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    micro_rec = total_tp / total_gt if total_gt > 0 else 0.0
    micro_f1 = (2 * micro_prec * micro_rec / (micro_prec + micro_rec)) if (micro_prec + micro_rec) > 0 else 0.0

    macro_prec = float(np.mean([v["precision"] for v in present_classes])) if present_classes else 0.0
    macro_rec = float(np.mean([v["recall"] for v in present_classes])) if present_classes else 0.0
    macro_f1 = float(np.mean([v["f1"] for v in present_classes])) if present_classes else 0.0
    weighted_f1 = float(sum(v["f1"] * v["gt_count"] for v in present_classes) / max(total_gt, 1))
    all_ious = [x for vals in tp_mask_ious.values() for x in vals]

    day_summary = {}
    for d, st in sorted(day_stats.items()):
        p = st["tp"] / (st["tp"] + st["fp"]) if (st["tp"] + st["fp"]) > 0 else 0.0
        r = st["tp"] / st["gt"] if st["gt"] > 0 else 0.0
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        day_summary[d] = {
            "images": st["images"],
            "gt": st["gt"],
            "tp": st["tp"],
            "fp": st["fp"],
            "fn": st["fn"],
            "precision": p,
            "recall": r,
            "f1": f1,
            "mean_mask_iou": float(np.mean(st["mask_ious"])) if st["mask_ious"] else 0.0,
        }

    return {
        "mode": mode,
        "confusion_matrix": cm,
        "per_class": per_class,
        "aggregate": {
            "total_gt": total_gt,
            "total_tp": total_tp,
            "total_fp": total_fp,
            "total_fn": total_fn,
            "micro_precision": micro_prec,
            "micro_recall": micro_rec,
            "micro_f1": micro_f1,
            "macro_precision": macro_prec,
            "macro_recall": macro_rec,
            "macro_f1": macro_f1,
            "weighted_f1": weighted_f1,
            "mean_tp_mask_iou": float(np.mean(all_ious)) if all_ious else 0.0,
            "flower_imgs_with_preds": flower_imgs_with_preds,
            "flower_leaf_collisions": flower_leaf_collisions,
            "flower_leaf_collision_rate": flower_leaf_collisions / max(flower_imgs_with_preds, 1),
        },
        "by_day": day_summary,
        "by_scale": scale_stats,
        "image_errors": sorted(image_error_scores, key=lambda x: -x["errors"]),
    }


def compute_coco_ap(records, use_mask=True, iou_thresholds=(0.50,), apply_nms=False):
    """Computes COCO 101-point interpolated AP per class and mAP across the supplied IoU thresholds."""
    ap_table = {c: {} for c in range(1, 7)}
    pr_curves_50 = {}

    for c in range(1, 7):
        total_gt_c = sum(int((r["gt_labels"] == c).sum()) for r in records)
        if total_gt_c == 0:
            for t in iou_thresholds:
                ap_table[c][t] = None
            continue

        preds_c = []
        gt_by_img = {}
        for img_i, rec in enumerate(records):
            g_mask = rec["gt_labels"] == c
            gt_by_img[img_i] = {
                "boxes": rec["gt_boxes"][g_mask],
                "masks": rec["gt_masks"][g_mask],
            }
            if apply_nms:
                pb, pl, ps, pm = apply_filter_mode(rec, mode="deployed", class_thresholds={k: 0.05 for k in range(1, 7)})
            else:
                pb, pl, ps, pm = rec["boxes"], rec["labels"], rec["scores"], rec["masks"]

            p_idx = np.where(pl == c)[0]
            for j in p_idx:
                preds_c.append((float(ps[j]), img_i, pb[j], pm[j]))

        preds_c.sort(key=lambda x: -x[0])

        matched_iou_per_pred = []
        for score, img_i, p_box, p_mask in preds_c:
            gts = gt_by_img[img_i]
            if len(gts["boxes"]) == 0:
                matched_iou_per_pred.append((score, img_i, np.zeros((0,), dtype=np.float32)))
                continue
            if use_mask:
                ious, _ = mask_iou_and_dice_np(gts["masks"], p_mask[None, ...])
                matched_iou_per_pred.append((score, img_i, ious[:, 0]))
            else:
                ious = box_iou_np(gts["boxes"], p_box[None, ...])
                matched_iou_per_pred.append((score, img_i, ious[:, 0]))

        for t in iou_thresholds:
            used_gt = {img_i: np.zeros(len(gt_by_img[img_i]["boxes"]), dtype=bool) for img_i in gt_by_img}
            tps = np.zeros(len(matched_iou_per_pred), dtype=np.float32)
            fps = np.zeros(len(matched_iou_per_pred), dtype=np.float32)

            for k, (score, img_i, gt_ious) in enumerate(matched_iou_per_pred):
                if len(gt_ious) == 0:
                    fps[k] = 1.0
                    continue
                avail = np.where(~used_gt[img_i])[0]
                if len(avail) == 0:
                    fps[k] = 1.0
                    continue
                best_local = avail[int(np.argmax(gt_ious[avail]))]
                if gt_ious[best_local] >= t:
                    used_gt[img_i][best_local] = True
                    tps[k] = 1.0
                else:
                    fps[k] = 1.0

            tp_cum = np.cumsum(tps)
            fp_cum = np.cumsum(fps)
            recalls = tp_cum / total_gt_c
            precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)

            mrec = np.concatenate(([0.0], recalls, [1.0]))
            mpre = np.concatenate(([0.0], precisions, [0.0]))
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            recall_grid = np.linspace(0.0, 1.0, 101)
            interp_pre = np.array([mpre[mrec >= r].max() if np.any(mrec >= r) else 0.0 for r in recall_grid])
            ap = float(np.mean(interp_pre))
            ap_table[c][t] = ap
            if abs(t - 0.50) < 1e-6:
                pr_curves_50[CLASS_NAMES[c]] = (recalls, precisions, ap)

    present = [c for c in range(1, 7) if ap_table[c][iou_thresholds[0]] is not None]
    map_per_thresh = {
        t: float(np.mean([ap_table[c][t] for c in present])) if present else 0.0
        for t in iou_thresholds
    }
    overall_map = float(np.mean(list(map_per_thresh.values()))) if map_per_thresh else 0.0
    return {
        "per_class_ap": {CLASS_NAMES[c]: ap_table[c] for c in range(1, 7)},
        "map_per_thresh": map_per_thresh,
        "overall_map": overall_map,
        "pr_curves_50": pr_curves_50,
    }


def sweep_optimal_thresholds(records, iou_thresh=0.50):
    """Sweeps confidence thresholds [0.25..0.85] per class to identify F1-optimal thresholds."""
    thresholds = np.round(np.arange(0.25, 0.86, 0.05), 2)
    sweep = {CLASS_NAMES[c]: [] for c in range(1, 7)}
    best_thresh = {}

    for th in thresholds:
        res = evaluate_detection_and_cm(records, mode="raw", conf_thresh=float(th), iou_thresh=iou_thresh)
        for c in range(1, 7):
            cname = CLASS_NAMES[c]
            sweep[cname].append({
                "threshold": float(th),
                "precision": res["per_class"][cname]["precision"],
                "recall": res["per_class"][cname]["recall"],
                "f1": res["per_class"][cname]["f1"],
            })

    for c in range(1, 7):
        cname = CLASS_NAMES[c]
        best_pt = max(sweep[cname], key=lambda x: (x["f1"], x["precision"]))
        best_thresh[c] = best_pt

    return thresholds.tolist(), sweep, best_thresh


def plot_confusion_matrix(cm, title, out_path, normalize=False):
    """Plots and saves an annotated 7x7 canopy instance confusion matrix heatmap."""
    row_labels = CLASS_NAMES[1:] + ["Ghost FP\n(Background)"]
    col_labels = CLASS_NAMES[1:] + ["Missed\n(FN)"]

    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        disp = np.divide(cm.astype(np.float32), np.maximum(row_sums, 1), where=row_sums > 0) * 100.0
    else:
        disp = cm.astype(np.float32)

    fig, ax = plt.subplots(figsize=(10.5, 8.5))
    im = ax.imshow(disp, interpolation="nearest", cmap="Blues")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Row Percentage (%)" if normalize else "Instance Count", fontsize=11)

    ax.set_xticks(np.arange(len(col_labels)))
    ax.set_yticks(np.arange(len(row_labels)))
    ax.set_xticklabels(col_labels, rotation=30, ha="right", fontsize=10)
    ax.set_yticklabels(row_labels, fontsize=10)
    ax.set_xlabel("Predicted Class", fontsize=12, fontweight="bold")
    ax.set_ylabel("Ground Truth Class", fontsize=12, fontweight="bold")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=14)

    thresh = disp.max() * 0.55 if disp.max() > 0 else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            val_text = f"{disp[i, j]:.1f}%\n({cm[i, j]})" if normalize else f"{cm[i, j]}"
            color = "white" if disp[i, j] > thresh else "black"
            ax.text(j, i, val_text, ha="center", va="center", color=color, fontsize=9, fontweight="bold" if i == j else "normal")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_pr_curves(pr_curves, map50, out_path):
    """Plots per-class Mask AP@0.50 Precision-Recall curves."""
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for cname, (rec, prec, ap) in pr_curves.items():
        ax.plot(rec, prec, linewidth=2.2, label=f"{cname} (AP@0.50 = {ap * 100:.1f}%)")
    ax.set_xlim([0.0, 1.02])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("Recall", fontsize=12, fontweight="bold")
    ax.set_ylabel("Precision", fontsize=12, fontweight="bold")
    ax.set_title(f"Per-Class Mask Precision-Recall Curves (mAP@0.50 = {map50 * 100:.1f}%)", fontsize=13, fontweight="bold")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=10)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_threshold_sweep(thresholds, sweep, out_path):
    """Plots F1-score vs. confidence threshold per class to validate adaptive thresholding."""
    fig, ax = plt.subplots(figsize=(9.5, 6))
    for c in range(1, 7):
        cname = CLASS_NAMES[c]
        f1s = [pt["f1"] * 100.0 for pt in sweep[cname]]
        if max(f1s) > 0:
            ax.plot(thresholds, f1s, marker="o", linewidth=2, label=cname)
    ax.axvline(0.50, color="gray", linestyle="--", linewidth=1.2, label="Default Conf (0.50)")
    ax.axvline(0.70, color="green", linestyle=":", linewidth=1.5, label="Leaf Thresh (0.70)")
    ax.set_xlabel("Confidence Threshold", fontsize=12, fontweight="bold")
    ax.set_ylabel("F1-Score (%)", fontsize=12, fontweight="bold")
    ax.set_title("Confidence Threshold Sensitivity Sweep (Unseen Test Set)", fontsize=13, fontweight="bold")
    ax.set_ylim([0, 105])
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9.5)
    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def plot_day_and_scale_breakdown(deployed_res, out_path):
    """Plots cross-day generalization and instance-scale recall/precision."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    days = list(deployed_res["by_day"].keys())
    precs = [deployed_res["by_day"][d]["precision"] * 100 for d in days]
    recs = [deployed_res["by_day"][d]["recall"] * 100 for d in days]
    f1s = [deployed_res["by_day"][d]["f1"] * 100 for d in days]
    x = np.arange(len(days))
    w = 0.25
    axes[0].bar(x - w, precs, w, label="Precision")
    axes[0].bar(x, recs, w, label="Recall")
    axes[0].bar(x + w, f1s, w, label="F1-Score")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{d}\n(n={deployed_res['by_day'][d]['images']})" for d in days])
    axes[0].set_ylim([0, 105])
    axes[0].set_ylabel("Percentage (%)")
    axes[0].set_title("Cross-Day Generalization (Deployed Pipeline)")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].legend()

    buckets = ["small", "medium", "large"]
    labels_s = ["Small\n(<32² px)", "Medium\n(32²–96² px)", "Large\n(>96² px)"]
    scale_rec = [
        (deployed_res["by_scale"][b]["tp"] / deployed_res["by_scale"][b]["gt"] * 100)
        if deployed_res["by_scale"][b]["gt"] > 0 else 0.0
        for b in buckets
    ]
    bars = axes[1].bar(labels_s, scale_rec, color=["#e67e22", "#3498db", "#2ecc71"], width=0.5)
    for bar, b in zip(bars, buckets):
        gt_n = deployed_res["by_scale"][b]["gt"]
        tp_n = deployed_res["by_scale"][b]["tp"]
        axes[1].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 2, f"{tp_n}/{gt_n}", ha="center", fontsize=10, fontweight="bold")
    axes[1].set_ylim([0, 110])
    axes[1].set_ylabel("Recall (%)")
    axes[1].set_title("Detection Recall by Organ Scale (1024×768)")
    axes[1].grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


def render_annotated_panel(img_bgr, boxes, labels, masks, scores=None, title="Panel"):
    """Draws mask contours, bounding boxes, and labels onto a BGR canvas."""
    canvas = img_bgr.copy()
    overlay = canvas.copy()
    for i in range(len(boxes)):
        b = boxes[i].astype(int)
        lbl = int(labels[i])
        color = COLORS_BGR[lbl]
        m = masks[i] > 0
        overlay[m] = color
        contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(canvas, contours, -1, color, 2)
        cv2.rectangle(canvas, (b[0], b[1]), (b[2], b[3]), color, 2)
        txt = f"{CLASS_NAMES[lbl]} {scores[i]:.2f}" if scores is not None else CLASS_NAMES[lbl]
        cv2.putText(canvas, txt, (b[0], max(b[1] - 4, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.35, canvas, 0.65, 0, canvas)
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 30), (20, 20, 20), -1)
    cv2.putText(canvas, title, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    return canvas


def export_error_gallery(dataset, records, deployed_res, out_dir, top_k=6):
    """Exports side-by-side GT vs. Prediction comparison panels for top error images."""
    os.makedirs(out_dir, exist_ok=True)
    rec_by_idx = {r["idx"]: r for r in records}
    top_errors = deployed_res["image_errors"][:top_k]

    for rank, err in enumerate(top_errors, start=1):
        rec = rec_by_idx[err["idx"]]
        img_pil, _ = dataset[err["idx"]]
        img_bgr = cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)

        gt_panel = render_annotated_panel(
            img_bgr, rec["gt_boxes"], rec["gt_labels"], rec["gt_masks"],
            title=f"GROUND TRUTH | {err['day_tag']} | GT={len(rec['gt_boxes'])}",
        )
        pb, pl, ps, pm = apply_filter_mode(rec, mode="deployed")
        pred_panel = render_annotated_panel(
            img_bgr, pb, pl, pm, scores=ps,
            title=f"PREDICTION | TP={err['tp']} FP={err['fp']} FN={err['fn']}",
        )
        combined = np.hstack([gt_panel, pred_panel])
        out_file = os.path.join(out_dir, f"rank{rank}_{err['day_tag']}_{err['file_name']}")
        cv2.imwrite(out_file, combined)


def run_unannotated_tta_stress_test(model, root_dir, device, out_dir, max_per_day=8):
    """
    Annotation-free reliability check on preserved unannotated Day 06
    using horizontal-flip Test-Time Augmentation (TTA) IoU consistency.
    """
    zip_candidates = sorted(glob.glob(os.path.join(root_dir, "dataset_day_*", "processed_day*.zip")))
    target_zips = [z for z in zip_candidates if "day06" in os.path.basename(z).lower()]
    if not target_zips:
        return {}

    os.makedirs(out_dir, exist_ok=True)
    results = {}
    target_w, target_h = 1024, 768

    for zp in target_zips:
        day_name = os.path.basename(zp).replace(".zip", "")
        with zipfile.ZipFile(zp, "r") as zf:
            img_entries = sorted([n for n in zf.namelist() if n.lower().endswith((".png", ".jpg", ".jpeg"))])
            if not img_entries:
                continue
            step = max(len(img_entries) // max_per_day, 1)
            sampled = img_entries[::step][:max_per_day]

            cons_scores, det_counts, conf_means = [], [], []
            for entry in sampled:
                raw_bytes = zf.read(entry)
                img_pil = Image.open(BytesIO(raw_bytes)).convert("RGB").resize((target_w, target_h), Image.BILINEAR)
                img_flip = img_pil.transpose(Image.FLIP_LEFT_RIGHT)

                with torch.no_grad():
                    p1 = model(F.to_tensor(img_pil).unsqueeze(0).to(device))[0]
                    p2 = model(F.to_tensor(img_flip).unsqueeze(0).to(device))[0]

                def filter_deployed(p):
                    sc = p["scores"].cpu().numpy()
                    lb = p["labels"].cpu().numpy()
                    bx = p["boxes"].cpu().numpy()
                    mk = (p["masks"].squeeze(1).cpu().numpy() >= 0.5).astype(np.uint8) if len(sc) else np.zeros((0, target_h, target_w), dtype=np.uint8)
                    keep = [i for i in range(len(sc)) if sc[i] >= DEPLOYED_THRESHOLDS.get(int(lb[i]), 0.50)]
                    if not keep:
                        return bx[:0], lb[:0], sc[:0], mk[:0]
                    fb, fl, fs, fm = bx[keep], lb[keep], sc[keep], mk[keep]
                    nk = ops.nms(torch.from_numpy(fb).float(), torch.from_numpy(fs).float(), 0.35).numpy()
                    return fb[nk], fl[nk], fs[nk], fm[nk]

                b1, l1, s1, m1 = filter_deployed(p1)
                b2, l2, s2, m2 = filter_deployed(p2)

                if len(b2) > 0:
                    b2_unflip = b2.copy()
                    b2_unflip[:, 0] = target_w - b2[:, 2]
                    b2_unflip[:, 2] = target_w - b2[:, 0]
                    b2 = b2_unflip

                det_counts.append(len(b1))
                if len(s1) > 0:
                    conf_means.append(float(np.mean(s1)))

                if len(b1) > 0 and len(b2) > 0:
                    ious = box_iou_np(b1, b2)
                    same_cls = (l1[:, None] == l2[None, :]).astype(np.float32)
                    best_match = (ious * same_cls).max(axis=1)
                    cons_scores.append(float(np.mean(best_match)))
                elif len(b1) == 0 and len(b2) == 0:
                    cons_scores.append(1.0)
                else:
                    cons_scores.append(0.0)

            results[day_name] = {
                "sampled_images": len(sampled),
                "mean_detections_per_image": float(np.mean(det_counts)),
                "mean_confidence": float(np.mean(conf_means)) if conf_means else 0.0,
                "tta_flip_consistency_iou": float(np.mean(cons_scores)) if cons_scores else 0.0,
            }
    return results


def save_csv_and_markdown(raw_res, deployed_res, box_ap_res, mask_ap_res, mask_ap_coco, best_thresh, tta_res, out_dir, total_test_imgs, model_meta=None, active_thresholds=None):
    """Exports per-class CSV, full JSON summary, and human-readable TEST_REPORT.md."""
    csv_path = os.path.join(out_dir, "per_class_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "mode", "class_name", "gt_count", "tp", "fp", "fn",
            "precision_pct", "recall_pct", "f1_pct", "mean_mask_iou_pct", "mean_mask_dice_pct",
            "box_ap50_pct", "mask_ap50_pct", "mask_ap75_pct", "mask_map_50_95_pct",
        ])
        for mode_label, res in (("raw_0.50", raw_res), ("deployed_nms", deployed_res)):
            for cname, m in res["per_class"].items():
                b_ap50 = box_ap_res["per_class_ap"][cname].get(0.50)
                m_ap50 = mask_ap_res["per_class_ap"][cname].get(0.50)
                m_ap75 = mask_ap_coco["per_class_ap"][cname].get(0.75)
                vals_coco = [v for v in mask_ap_coco["per_class_ap"][cname].values() if v is not None]
                m_coco = float(np.mean(vals_coco)) if vals_coco else None
                writer.writerow([
                    mode_label, cname, m["gt_count"], m["tp"], m["fp"], m["fn"],
                    round(m["precision"] * 100, 2), round(m["recall"] * 100, 2), round(m["f1"] * 100, 2),
                    round(m["mean_mask_iou"] * 100, 2), round(m["mean_mask_dice"] * 100, 2),
                    round(b_ap50 * 100, 2) if b_ap50 is not None else "N/A",
                    round(m_ap50 * 100, 2) if m_ap50 is not None else "N/A",
                    round(m_ap75 * 100, 2) if m_ap75 is not None else "N/A",
                    round(m_coco * 100, 2) if m_coco is not None else "N/A",
                ])

    summary = {
        "model_meta": model_meta or {},
        "active_thresholds": {CLASS_NAMES[k]: v for k, v in (active_thresholds or DEPLOYED_THRESHOLDS).items()},
        "test_images": total_test_imgs,
        "raw_mode": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in raw_res.items()},
        "deployed_mode": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in deployed_res.items()},
        "coco_metrics": {
            "box_map_50": box_ap_res["map_per_thresh"][0.50],
            "mask_map_50": mask_ap_res["map_per_thresh"][0.50],
            "mask_map_75": mask_ap_coco["map_per_thresh"][0.75],
            "mask_map_50_95": mask_ap_coco["overall_map"],
        },
        "f1_optimal_thresholds": {CLASS_NAMES[c]: best_thresh[c] for c in range(1, 7)},
        "unannotated_tta_stress_test": tta_res,
    }
    json_path = os.path.join(out_dir, "test_metrics_summary.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    m_info = model_meta or {}
    arch_str = m_info.get("arch", "baseline_maskrcnn")
    ckpt_str = m_info.get("weights_name", "canopy_maskrcnn.pth")
    split_desc = m_info.get("split_desc", f"{total_test_imgs} unseen images")
    lines = [
        f"# Independent Test Evaluation Report ({arch_str})",
        "",
        f"- **Evaluated Checkpoint:** `{ckpt_str}` (`{m_info.get('params_millions', 0):.2f}M` params, `{m_info.get('weights_mb', 0):.1f} MB`, `{m_info.get('fps', 0):.2f} FPS` / `{m_info.get('mean_latency_ms', 0):.1f} ms/img`)",
        f"- **Test Partition:** {split_desc} (**{total_test_imgs} images**, **{deployed_res['aggregate']['total_gt']} instances**)",
        "",
        "## 1. Aggregate COCO & Instance Metrics",
        f"- **Box mAP@0.50:** {box_ap_res['map_per_thresh'][0.50]*100:.2f}%",
        f"- **Mask mAP@0.50:** {mask_ap_res['map_per_thresh'][0.50]*100:.2f}%",
        f"- **Mask mAP@0.75:** {mask_ap_coco['map_per_thresh'][0.75]*100:.2f}%",
        f"- **Mask mAP@[0.50:0.95]:** {mask_ap_coco['overall_map']*100:.2f}%",
        "",
        "| Mode | Micro P | Micro R | Micro F1 | Macro F1 | Weighted F1 | Mean TP Mask IoU | Flower-Leaf Collision |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, r in (("Raw (conf>=0.50)", raw_res), ("Deployed (Adaptive + NMS)", deployed_res)):
        a = r["aggregate"]
        lines.append(
            f"| {label} | {a['micro_precision']*100:.1f}% | {a['micro_recall']*100:.1f}% | "
            f"{a['micro_f1']*100:.1f}% | {a['macro_f1']*100:.1f}% | {a['weighted_f1']*100:.1f}% | "
            f"{a['mean_tp_mask_iou']*100:.1f}% | {a['flower_leaf_collisions']}/{a['flower_imgs_with_preds']} ({a['flower_leaf_collision_rate']*100:.1f}%) |"
        )

    lines += [
        "",
        "## 2. Per-Class Performance (Deployed Pipeline: Adaptive Thresholds + NMS 0.35)",
        "| Class | GT | TP | FP | FN | Precision | Recall | F1 | Mask IoU | Mask AP@0.50 | Test F1-Opt Conf |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for c in range(1, 7):
        cname = CLASS_NAMES[c]
        m = deployed_res["per_class"][cname]
        ap50 = mask_ap_res["per_class_ap"][cname].get(0.50)
        ap_str = f"{ap50*100:.1f}%" if ap50 is not None else "N/A"
        opt_th = best_thresh[c]["threshold"]
        lines.append(
            f"| **{cname}** | {m['gt_count']} | {m['tp']} | {m['fp']} | {m['fn']} | "
            f"{m['precision']*100:.1f}% | {m['recall']*100:.1f}% | {m['f1']*100:.1f}% | "
            f"{m['mean_mask_iou']*100:.1f}% | {ap_str} | {opt_th:.2f} |"
        )

    lines += ["", "## 3. Cross-Day Generalization (Deployed Pipeline)",
              "| Day | Images | GT | TP | FP | FN | Precision | Recall | F1 | Mean Mask IoU |",
              "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"]
    for d, st in deployed_res["by_day"].items():
        lines.append(
            f"| {d} | {st['images']} | {st['gt']} | {st['tp']} | {st['fp']} | {st['fn']} | "
            f"{st['precision']*100:.1f}% | {st['recall']*100:.1f}% | {st['f1']*100:.1f}% | {st['mean_mask_iou']*100:.1f}% |"
        )

    if tta_res:
        lines += ["", "## 4. Unannotated Days TTA Flip-Consistency Stress Test",
                  "| Day Archive | Sampled | Mean Detections/Img | Mean Confidence | TTA Flip IoU Consistency |",
                  "| :--- | :---: | :---: | :---: | :---: |"]
        for d, st in tta_res.items():
            lines.append(
                f"| {d} | {st['sampled_images']} | {st['mean_detections_per_image']:.2f} | "
                f"{st['mean_confidence']*100:.1f}% | {st['tta_flip_consistency_iou']*100:.1f}% |"
            )

    md_path = os.path.join(out_dir, "TEST_REPORT.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Independent zero-leakage test evaluation for Canopy Models.")
    parser.add_argument("--data-root", type=str, default=None, help="Root directory containing datasets and weights.")
    parser.add_argument("--arch", type=str, default="baseline_maskrcnn",
                        choices=["baseline_maskrcnn", "attn_deform_maskrcnn"],
                        help="Model architecture corresponding to the checkpoint.")
    parser.add_argument("--weights", type=str, default=None, help="Path to model .pth weights.")
    parser.add_argument("--manifest", type=str, default=None, help="Split manifest JSON from train.py.")
    parser.add_argument("--split", type=str, default="test", choices=["test", "val"], help="Which manifest partition to evaluate.")
    parser.add_argument("--calibration", type=str, default=None, help="Optional validation-calibrated thresholds JSON.")
    parser.add_argument("--xmls", nargs="+", default=None, help="Explicit list of unseen test XML files (when no manifest is given).")
    parser.add_argument("--out-dir", type=str, default=None, help="Output directory for confusion matrices and reports.")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU threshold for confusion matrix matching.")
    parser.add_argument("--conf", type=float, default=0.50, help="Raw mode confidence threshold.")
    parser.add_argument("--img-dir", type=str, default=None, help="Image folder matched by stem (default: from manifest).")
    parser.add_argument("--target-size", type=int, nargs=2, default=None, metavar=("W", "H"),
                        help="Network input size (default: from manifest, else 1024 768).")
    parser.add_argument("--run-tta", action="store_true", help="Also run TTA flip-consistency on unannotated Day 06.")
    args = parser.parse_args()

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Running independent test suite ({args.arch}) on: {device}")

    root_dir = os.path.abspath(args.data_root) if args.data_root else resolve_project_root()
    default_ckpt = "canopy_model1_attn_deform_maskrcnn.pth" if args.arch == "attn_deform_maskrcnn" else "canopy_maskrcnn.pth"
    weights_path = args.weights or os.path.join(root_dir, default_ckpt)
    if not os.path.exists(weights_path):
        print(f"Error: Weights file not found at {weights_path}")
        return

    out_dir = args.out_dir or os.path.join(root_dir, "test_results")
    os.makedirs(out_dir, exist_ok=True)

    active_thresholds = dict(DEPLOYED_THRESHOLDS)
    if args.calibration and os.path.exists(args.calibration):
        with open(args.calibration, "r", encoding="utf-8") as f:
            cal = json.load(f)
        for k, v in cal.get("optimal_thresholds", {}).items():
            active_thresholds[int(k)] = float(v)
        print(f"Loaded validation-calibrated thresholds: {active_thresholds}")

    if args.arch == "attn_deform_maskrcnn":
        model = get_attention_deformable_maskrcnn(num_classes=NUM_CLASSES, pretrained=False)
    else:
        model = get_instance_segmentation_model(num_classes=NUM_CLASSES)

    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))

    manifest = None
    if args.manifest and os.path.exists(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
    # Input size / image folder: CLI > manifest (written by train.py) > legacy default
    target_size = tuple(args.target_size) if args.target_size else tuple((manifest or {}).get("target_size") or (1024, 768))
    img_dir = args.img_dir or (manifest or {}).get("img_dir")
    if manifest is not None and manifest.get("target_size"):
        configure_input_size(model, target_size)
    elif args.target_size:
        configure_input_size(model, target_size)
    print(f"Evaluation input size (W x H): {target_size[0]} x {target_size[1]} | image dir: {img_dir or root_dir}")
    model.to(device)
    model.eval()

    if manifest is not None:
        xml_files = manifest["xml_files"]
        dataset = CanopyDataset(xml_source=xml_files, image_root_dir=root_dir, target_size=target_size, image_dir=img_dir)
        indices = manifest[f"{args.split}_indices"]
        split_desc = f"Manifest '{args.split.upper()}' split ({manifest['split_mode']}, seed={manifest['seed']})"
    else:
        xml_files = args.xmls if args.xmls else [os.path.join(root_dir, p) for p in DEFAULT_TEST_XMLS]
        xml_files = [x for x in xml_files if os.path.exists(x)]
        if not xml_files:
            print("Error: No unseen test XML files found.")
            return
        dataset = CanopyDataset(xml_source=xml_files, image_root_dir=root_dir, target_size=target_size, image_dir=img_dir)
        indices = list(range(len(dataset)))
        split_desc = "Unseen cross-day XMLs"

    records = run_inference_cache(model, dataset, indices, device, target_size=target_size)
    latencies = [r["latency_ms"] for r in records]
    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    weights_mb = os.path.getsize(weights_path) / (1024 * 1024)
    model_meta = {
        "arch": args.arch,
        "weights_name": os.path.basename(weights_path),
        "params_millions": params_m,
        "weights_mb": weights_mb,
        "mean_latency_ms": mean_lat,
        "fps": 1000.0 / max(mean_lat, 1e-6),
        "split_desc": split_desc,
    }

    raw_res = evaluate_detection_and_cm(records, mode="raw", conf_thresh=args.conf, iou_thresh=args.iou)
    deployed_res = evaluate_detection_and_cm(records, mode="deployed", conf_thresh=args.conf, class_thresholds=active_thresholds, iou_thresh=args.iou)

    box_ap_res = compute_coco_ap(records, use_mask=False, iou_thresholds=(0.50,))
    mask_ap_res = compute_coco_ap(records, use_mask=True, iou_thresholds=(0.50,))
    coco_thresh = tuple(round(0.50 + 0.05 * i, 2) for i in range(10))
    mask_ap_coco = compute_coco_ap(records, use_mask=True, iou_thresholds=coco_thresh)

    thresholds, sweep, best_thresh = sweep_optimal_thresholds(records, iou_thresh=args.iou)

    tta_res = {}
    if args.run_tta:
        print("\nRunning annotation-free TTA consistency test on preserved unannotated Day 06...")
        tta_res = run_unannotated_tta_stress_test(model, root_dir, device, os.path.join(out_dir, "unannotated_tta"))

    plot_confusion_matrix(
        raw_res["confusion_matrix"],
        f"{args.arch} Confusion Matrix — Raw (Conf>={args.conf:.2f}, IoU>={args.iou:.2f})",
        os.path.join(out_dir, "confusion_matrix_raw_counts.png"),
        normalize=False,
    )
    plot_confusion_matrix(
        raw_res["confusion_matrix"],
        f"{args.arch} Confusion Matrix (%) — Raw (Conf>={args.conf:.2f})",
        os.path.join(out_dir, "confusion_matrix_raw_normalized.png"),
        normalize=True,
    )
    plot_confusion_matrix(
        deployed_res["confusion_matrix"],
        f"{args.arch} Confusion Matrix — Deployed (Calibrated + NMS 0.35)",
        os.path.join(out_dir, "confusion_matrix_deployed_counts.png"),
        normalize=False,
    )
    plot_confusion_matrix(
        deployed_res["confusion_matrix"],
        f"{args.arch} Confusion Matrix (%) — Deployed (Calibrated + NMS 0.35)",
        os.path.join(out_dir, "confusion_matrix_deployed_normalized.png"),
        normalize=True,
    )
    plot_pr_curves(mask_ap_res["pr_curves_50"], mask_ap_res["map_per_thresh"][0.50], os.path.join(out_dir, "pr_curves_mask_ap50.png"))
    plot_threshold_sweep(thresholds, sweep, os.path.join(out_dir, "threshold_f1_sweep.png"))
    plot_day_and_scale_breakdown(deployed_res, os.path.join(out_dir, "cross_day_and_scale_performance.png"))
    export_error_gallery(dataset, records, deployed_res, os.path.join(out_dir, "error_gallery"), top_k=6)

    save_csv_and_markdown(
        raw_res, deployed_res, box_ap_res, mask_ap_res, mask_ap_coco,
        best_thresh, tta_res, out_dir, len(indices),
        model_meta=model_meta, active_thresholds=active_thresholds,
    )

    print("\n" + "=" * 78)
    print(f"   INDEPENDENT TEST SUMMARY ({args.arch}) — {len(indices)} IMAGES")
    print(f"   Params: {params_m:.2f}M | Size: {weights_mb:.1f} MB | Speed: {model_meta['fps']:.2f} FPS ({mean_lat:.1f} ms)")
    print("=" * 78)
    print(f"Box mAP@0.50: {box_ap_res['map_per_thresh'][0.50]*100:.2f}% | "
          f"Mask mAP@0.50: {mask_ap_res['map_per_thresh'][0.50]*100:.2f}% | "
          f"Mask mAP@0.75: {mask_ap_coco['map_per_thresh'][0.75]*100:.2f}% | "
          f"Mask mAP@[0.50:0.95]: {mask_ap_coco['overall_map']*100:.2f}%")
    for title, r in (("RAW (conf>=0.50)", raw_res), ("DEPLOYED (Calibrated + NMS 0.35)", deployed_res)):
        a = r["aggregate"]
        print(f"\n[{title}] Micro P={a['micro_precision']*100:.1f}% | R={a['micro_recall']*100:.1f}% | "
              f"F1={a['micro_f1']*100:.1f}% | Macro F1={a['macro_f1']*100:.1f}% | "
              f"Mean TP Mask IoU={a['mean_tp_mask_iou']*100:.1f}%")
    print(f"\nAll plots, confusion matrices, CSV, JSON, and report saved to: {out_dir}")


if __name__ == "__main__":
    main()
