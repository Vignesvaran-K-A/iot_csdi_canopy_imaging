"""
Model-agnostic evaluation harness for the canopy instance-segmentation comparison.

Every model (YOLO baseline, Attention-Deformable Mask R-CNN, CanopySeg-Net) exports its
predictions on the Locked Test split as ONE COCO-results JSON file, in ORIGINAL image
pixel coordinates, and this script scores all of them identically.

Prediction file format (list of dicts):
  {"image_name": "<name attribute from the CVAT XML (or just its file stem)>",
   "category_id": 1..6 in CLASS_ORDER below (use --pred_class_names to remap other orders),
   "bbox": [x, y, w, h],                    # original-resolution pixels
   "score": 0.87,
   "segmentation": {"size": [H, W], "counts": "<COCO RLE string>"}}

Metrics produced
  1-2  Training / Validation loss curves          (from --history, if given)
  3-4  Box Precision / Recall                     (greedy matching, box IoU >= --iou, score >= --conf)
  5-6  Box mAP@50 / mAP@50:95                     (pycocotools COCOeval, iouType=bbox)
  7-8  Mask Precision / Recall                    (greedy matching, mask IoU >= --iou, score >= --conf)
  9-10 Mask mAP@50 / mAP@50:95                    (pycocotools COCOeval, iouType=segm)
  11   Dice coefficient                           (mean over matched true-positive masks)
  12   F1-score                                   (per class, micro, macro; box and mask)
  +    Confusion matrix (counts + %), mean TP mask IoU, per-class AP, count MAE per class,
       small/medium/large AP, params / GFLOPs / latency (from --speed_json, if given)

Usage
  python eval_harness.py --xml annotations_all_days.xml --split common_split.json --subset test \
      --pred predictions_test.json --model_name "Model 2 (Attn-Deform Mask R-CNN)" --out eval_model2 \
      [--history training_history.json] [--speed_json speed.json] [--class_conf calibration.json]
"""
import argparse
import contextlib
import csv
import io
import json
import os
import xml.etree.ElementTree as ET

import numpy as np
from pycocotools import mask as mask_utils
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLASS_ORDER = ["leaf", "flower", "bud", "pre_mature_pod", "mature_pod", "post_mature_pod"]
NC = len(CLASS_ORDER)
_ALIASES = {
    "premature_pod": "pre_mature_pod", "postmature_pod": "post_mature_pod", "pre_mature": "pre_mature_pod",
    "premature": "pre_mature_pod", "mature": "mature_pod", "post_mature": "post_mature_pod",
    "postmature": "post_mature_pod",
}


def norm_label(s):
    s = s.strip().lower().replace("-", "_").replace(" ", "_")
    return _ALIASES.get(s, s)


def stem_of(name):
    return os.path.splitext(os.path.basename(str(name).replace("\\", "/")))[0]


# ---------------------------------------------------------------------------
# Ground truth
# ---------------------------------------------------------------------------
def build_coco_gt(xml_path, image_names):
    """COCO ground truth (original resolution) for the given XML image names, in split order."""
    wanted = {stem_of(n): i + 1 for i, n in enumerate(image_names)}
    images, anns, found = [], [], set()
    ann_id = 1
    for img in ET.parse(xml_path).getroot().iter("image"):
        st = stem_of(img.get("name"))
        if st not in wanted or st in found:
            continue
        found.add(st)
        iid, w, h = wanted[st], int(img.get("width")), int(img.get("height"))
        images.append({"id": iid, "file_name": img.get("name"), "stem": st, "width": w, "height": h})
        for p in img.iter("polygon"):
            lab = norm_label(p.get("label"))
            if lab not in CLASS_ORDER:
                continue
            pts = [float(v) for q in p.get("points").split(";") if q for v in q.split(",")]
            if len(pts) < 6:
                continue
            rle = mask_utils.merge(mask_utils.frPyObjects([pts], h, w))
            area = float(mask_utils.area(rle))
            if area < 1:
                continue
            x, y, bw, bh = [float(v) for v in mask_utils.toBbox(rle)]
            rle["counts"] = rle["counts"].decode("ascii")
            anns.append({"id": ann_id, "image_id": iid, "category_id": CLASS_ORDER.index(lab) + 1,
                         "segmentation": rle, "area": area, "bbox": [x, y, bw, bh], "iscrowd": 0})
            ann_id += 1
    missing = [n for n in image_names if stem_of(n) not in found]
    if missing:
        raise SystemExit(f"ERROR: {len(missing)} split images not in XML, e.g. {missing[:3]}")
    images.sort(key=lambda d: d["id"])
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CLASS_ORDER)]
    return {"images": images, "annotations": anns, "categories": cats}


# ---------------------------------------------------------------------------
# Predictions
# ---------------------------------------------------------------------------
def load_predictions(pred_path, gt, pred_class_names=None, zero_based=False):
    with open(pred_path, "r", encoding="utf-8") as f:
        preds = json.load(f)
    stem_to_id = {im["stem"]: im["id"] for im in gt["images"]}
    remap = None
    if pred_class_names:
        names = [norm_label(n) for n in pred_class_names]
        bad = [n for n in names if n not in CLASS_ORDER]
        if bad:
            raise SystemExit(f"ERROR: unknown class names in --pred_class_names: {bad}")
        offset = 0 if zero_based else 1
        remap = {i + offset: CLASS_ORDER.index(n) + 1 for i, n in enumerate(names)}
    out, skipped = [], 0
    for p in preds:
        key = p.get("image_name", p.get("file_name"))
        iid = stem_to_id.get(stem_of(key)) if key is not None else p.get("image_id")
        if iid is None:
            skipped += 1
            continue
        cat = int(p["category_id"])
        if remap is not None:
            if cat not in remap:
                skipped += 1
                continue
            cat = remap[cat]
        if not 1 <= cat <= NC:
            skipped += 1
            continue
        seg = dict(p["segmentation"])
        if isinstance(seg.get("counts"), bytes):
            seg["counts"] = seg["counts"].decode("ascii")
        out.append({"image_id": iid, "category_id": cat, "bbox": [float(v) for v in p["bbox"]],
                    "score": float(p["score"]), "segmentation": seg})
    if skipped:
        print(f"WARNING: skipped {skipped} predictions (image not in split or unknown class)")
    return out


# ---------------------------------------------------------------------------
# COCO mAP
# ---------------------------------------------------------------------------
def run_cocoeval(gt, dets, iou_type):
    if not dets:
        z = {"map50_95": 0.0, "map50": 0.0, "map75": 0.0, "ap_small": 0.0, "ap_medium": 0.0, "ap_large": 0.0}
        return z, {c: {"ap50": 0.0, "ap50_95": 0.0} for c in CLASS_ORDER}
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO()
        coco_gt.dataset = json.loads(json.dumps(gt))
        coco_gt.createIndex()
        coco_dt = coco_gt.loadRes(json.loads(json.dumps(dets)))
        E = COCOeval(coco_gt, coco_dt, iou_type)
        E.evaluate()
        E.accumulate()
        E.summarize()
    s = E.stats
    # COCOeval returns -1 when a size bucket has no ground truth (e.g. no organ < 32x32 px at 4608x3456)
    na = lambda v: None if v < 0 else float(v)
    overall = {"map50_95": float(s[0]), "map50": float(s[1]), "map75": float(s[2]),
               "ap_small": na(s[3]), "ap_medium": na(s[4]), "ap_large": na(s[5])}
    prec = E.eval["precision"]  # [T, R, K, A, M]
    per_class = {}
    for k, cname in enumerate(CLASS_ORDER):
        p_all = prec[:, :, k, 0, -1]
        p50 = prec[0, :, k, 0, -1]
        ap50_95 = float(np.mean(p_all[p_all > -1])) if (p_all > -1).any() else 0.0
        ap50 = float(np.mean(p50[p50 > -1])) if (p50 > -1).any() else 0.0
        per_class[cname] = {"ap50": ap50, "ap50_95": ap50_95}
    return overall, per_class


# ---------------------------------------------------------------------------
# Matching-based P / R / F1 / Dice / confusion matrix
# ---------------------------------------------------------------------------
def _thr_for(cat, conf, class_conf):
    return class_conf.get(cat, conf) if class_conf else conf


def match_metrics(gt, dets, iou_type, iou_thr, conf, class_conf=None):
    """Greedy class-agnostic matching (highest score first, best unmatched GT with IoU >= iou_thr).
    A match with the wrong class fills the confusion matrix off-diagonal and counts as FP + FN.
    Confusion matrix rows = GT classes + 'Ghost FP (background)'; cols = predicted classes + 'Missed (FN)'."""
    gt_by_img, dt_by_img = {}, {}
    for a in gt["annotations"]:
        gt_by_img.setdefault(a["image_id"], []).append(a)
    for d in dets:
        if d["score"] >= _thr_for(d["category_id"], conf, class_conf):
            dt_by_img.setdefault(d["image_id"], []).append(d)

    cm = np.zeros((NC + 1, NC + 1), dtype=int)
    tp_ious = {c: [] for c in range(1, NC + 1)}
    count_err = {c: [] for c in range(1, NC + 1)}
    for im in gt["images"]:
        iid = im["id"]
        g = gt_by_img.get(iid, [])
        d = sorted(dt_by_img.get(iid, []), key=lambda x: -x["score"])
        for c in range(1, NC + 1):
            count_err[c].append(abs(sum(x["category_id"] == c for x in d) - sum(x["category_id"] == c for x in g)))
        if g and d:
            if iou_type == "segm":
                ious = mask_utils.iou([x["segmentation"] for x in d], [x["segmentation"] for x in g], [0] * len(g))
            else:
                ious = mask_utils.iou([x["bbox"] for x in d], [x["bbox"] for x in g], [0] * len(g))
            ious = np.asarray(ious, dtype=np.float64).reshape(len(d), len(g))
        else:
            ious = np.zeros((len(d), len(g)))
        g_used = np.zeros(len(g), dtype=bool)
        for di, det in enumerate(d):
            best_j, best_iou = -1, iou_thr
            for gj in range(len(g)):
                if not g_used[gj] and ious[di, gj] >= best_iou:
                    best_j, best_iou = gj, ious[di, gj]
            pc = det["category_id"]
            if best_j < 0:
                cm[NC, pc - 1] += 1                          # ghost FP (background)
            else:
                g_used[best_j] = True
                gc = g[best_j]["category_id"]
                cm[gc - 1, pc - 1] += 1
                if gc == pc:
                    tp_ious[gc].append(float(ious[di, best_j]))
        for gj, used in enumerate(g_used):
            if not used:
                cm[g[gj]["category_id"] - 1, NC] += 1        # missed (FN)

    per_class, tot_tp, tot_fp, tot_fn = {}, 0, 0, 0
    f1s = []
    for k, cname in enumerate(CLASS_ORDER):
        tp = int(cm[k, k])
        fp = int(cm[:, k].sum() - tp)
        fn = int(cm[k, :].sum() - tp)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        ious_k = tp_ious[k + 1]
        dice_k = [2 * v / (1 + v) for v in ious_k]
        per_class[cname] = {
            "gt": tp + fn, "tp": tp, "fp": fp, "fn": fn, "precision": p, "recall": r, "f1": f1,
            "mean_tp_iou": float(np.mean(ious_k)) if ious_k else 0.0,
            "mean_tp_dice": float(np.mean(dice_k)) if dice_k else 0.0,
            "count_mae": float(np.mean(count_err[k + 1])) if count_err[k + 1] else 0.0,
        }
        if tp + fn > 0:
            f1s.append(f1)
        tot_tp, tot_fp, tot_fn = tot_tp + tp, tot_fp + fp, tot_fn + fn
    mp = tot_tp / (tot_tp + tot_fp) if tot_tp + tot_fp else 0.0
    mr = tot_tp / (tot_tp + tot_fn) if tot_tp + tot_fn else 0.0
    all_ious = [v for vs in tp_ious.values() for v in vs]
    agg = {
        "precision": mp, "recall": mr, "f1_micro": 2 * mp * mr / (mp + mr) if mp + mr else 0.0,
        "f1_macro": float(np.mean(f1s)) if f1s else 0.0,
        "mean_tp_iou": float(np.mean(all_ious)) if all_ious else 0.0,
        "mean_tp_dice": float(np.mean([2 * v / (1 + v) for v in all_ious])) if all_ious else 0.0,
        "count_mae_mean": float(np.mean([per_class[c]["count_mae"] for c in CLASS_ORDER])),
        "ghost_fp": int(cm[NC, :NC].sum()), "missed": int(cm[:NC, NC].sum()),
    }
    return {"per_class": per_class, "aggregate": agg, "confusion_matrix": cm.tolist()}


# ---------------------------------------------------------------------------
# Plots and report
# ---------------------------------------------------------------------------
def plot_cm(cm, title, path, normalize):
    cm = np.asarray(cm, dtype=float)
    rows = CLASS_ORDER + ["Ghost FP (Bg)"]
    cols = CLASS_ORDER + ["Missed (FN)"]
    disp = cm.copy()
    if normalize:
        s = disp.sum(1, keepdims=True)
        disp = np.divide(disp, s, out=np.zeros_like(disp), where=s > 0) * 100
    fig, ax = plt.subplots(figsize=(10.5, 8.8))
    im = ax.imshow(disp, cmap="Blues")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(rows)
    ax.set_xlabel("Predicted class", fontweight="bold")
    ax.set_ylabel("Ground-truth class", fontweight="bold")
    ax.set_title(title, fontweight="bold")
    thr = disp.max() * 0.55 if disp.size and disp.max() > 0 else 1
    for i in range(disp.shape[0]):
        for j in range(disp.shape[1]):
            txt = f"{disp[i, j]:.1f}%" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=10,
                    color="white" if disp[i, j] > thr else "black",
                    fontweight="bold" if i == j and i < NC else "normal")
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close(fig)


def plot_history(history, path, title):
    ep = [h["epoch"] for h in history]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.plot(ep, [h["train_loss"] for h in history], marker="o", label="Training loss")
    if any(h.get("val_loss") is not None for h in history):
        ax.plot(ep, [h.get("val_loss") for h in history], marker="s", label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=170)
    plt.close(fig)


def pct(v):
    return "n/a" if v is None else f"{v * 100:.2f}%"


def write_reports(out, res, args):
    box, mask = res["box_match"], res["mask_match"]
    hist = res.get("loss")
    rows = [
        ("1", "Training loss (final epoch)",
         f"{hist['final_train_loss']:.4f}" if hist else "n/a (pass --history)"),
        ("2", "Validation loss (final / min)",
         f"{hist['final_val_loss']:.4f} / {hist['min_val_loss']:.4f}" if hist and hist.get("final_val_loss") is not None else "n/a"),
        ("3", "Box Precision", pct(box["aggregate"]["precision"])),
        ("4", "Box Recall", pct(box["aggregate"]["recall"])),
        ("5", "Box mAP@50", pct(res["box_coco"]["map50"])),
        ("6", "Box mAP@50:95", pct(res["box_coco"]["map50_95"])),
        ("7", "Mask Precision", pct(mask["aggregate"]["precision"])),
        ("8", "Mask Recall", pct(mask["aggregate"]["recall"])),
        ("9", "Mask mAP@50", pct(res["mask_coco"]["map50"])),
        ("10", "Mask mAP@50:95", pct(res["mask_coco"]["map50_95"])),
        ("11", "Dice (mean over TP masks)", pct(mask["aggregate"]["mean_tp_dice"])),
        ("12", "F1 (mask) micro / macro", f"{pct(mask['aggregate']['f1_micro'])} / {pct(mask['aggregate']['f1_macro'])}"),
    ]
    sp = res.get("speed") or {}
    md = [f"# Evaluation report: {args.model_name}", "",
          f"- Split: `{os.path.basename(args.split)}` / **{args.subset}** ({res['n_images']} images, {res['n_gt']} GT instances)",
          f"- Matching: IoU >= {args.iou}, score >= {args.conf}" + (" (per-class thresholds from --class_conf)" if args.class_conf else ""),
          f"- mAP: pycocotools COCOeval at original image resolution", ""]
    if sp:
        na = lambda k: "n/a" if sp.get(k) is None else sp.get(k)
        md += [f"- Params: {na('params_m')} M | GFLOPs: {na('gflops')} | "
               f"Latency: {na('latency_ms')} ms | FPS: {na('fps')} | Device: {na('device')}", ""]
    md += ["## Key metrics", "", "| # | Metric | Value |", "| :-: | :-- | :-: |"]
    md += [f"| {a} | {b} | {c} |" for a, b, c in rows]
    md += ["", f"Extra: mean TP mask IoU {pct(mask['aggregate']['mean_tp_iou'])} | Box F1 micro {pct(box['aggregate']['f1_micro'])} | "
           f"ghost FPs {mask['aggregate']['ghost_fp']} | missed {mask['aggregate']['missed']} | "
           f"mean count MAE/img {mask['aggregate']['count_mae_mean']:.2f} | "
           f"Mask AP small/medium/large {pct(res['mask_coco']['ap_small'])} / {pct(res['mask_coco']['ap_medium'])} / {pct(res['mask_coco']['ap_large'])}", "",
           "## Per-class (mask matching)", "",
           "| Class | GT | TP | FP | FN | Precision | Recall | F1 | Dice | Mask AP50 | Mask AP50:95 | Box AP50 | Count MAE |",
           "| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |"]
    for c in CLASS_ORDER:
        m = mask["per_class"][c]
        md.append(f"| {c} | {m['gt']} | {m['tp']} | {m['fp']} | {m['fn']} | {pct(m['precision'])} | {pct(m['recall'])} | "
                  f"{pct(m['f1'])} | {pct(m['mean_tp_dice'])} | {pct(res['mask_per_class'][c]['ap50'])} | "
                  f"{pct(res['mask_per_class'][c]['ap50_95'])} | {pct(res['box_per_class'][c]['ap50'])} | {m['count_mae']:.2f} |")
    md += ["", "## Confusion matrix (mask matching)", "", "![counts](confusion_matrix_counts.png)", "",
           "![normalized](confusion_matrix_normalized.png)", ""]
    if hist:
        md += ["## Loss curves", "", "![loss](loss_curves.png)", ""]
    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))

    with open(os.path.join(out, "per_class_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt", "mask_tp", "mask_fp", "mask_fn", "mask_precision", "mask_recall", "mask_f1",
                    "dice", "mask_ap50", "mask_ap50_95", "box_precision", "box_recall", "box_f1", "box_ap50",
                    "box_ap50_95", "count_mae"])
        for c in CLASS_ORDER:
            m, b = mask["per_class"][c], box["per_class"][c]
            w.writerow([c, m["gt"], m["tp"], m["fp"], m["fn"], round(m["precision"], 4), round(m["recall"], 4),
                        round(m["f1"], 4), round(m["mean_tp_dice"], 4), round(res["mask_per_class"][c]["ap50"], 4),
                        round(res["mask_per_class"][c]["ap50_95"], 4), round(b["precision"], 4), round(b["recall"], 4),
                        round(b["f1"], 4), round(res["box_per_class"][c]["ap50"], 4),
                        round(res["box_per_class"][c]["ap50_95"], 4), round(m["count_mae"], 3)])
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--xml", required=True)
    ap.add_argument("--split", required=True, help="common_split.json")
    ap.add_argument("--subset", default="test", choices=["train", "val", "test"])
    ap.add_argument("--pred", required=True, help="COCO-results JSON in original pixel coordinates")
    ap.add_argument("--model_name", default="model")
    ap.add_argument("--out", default="eval_results")
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--conf", type=float, default=0.50)
    ap.add_argument("--class_conf", default=None, help="Optional JSON {'optimal_thresholds': {'1': 0.4, ...}} (canonical ids)")
    ap.add_argument("--history", default=None, help="Optional training history JSON: list of {epoch, train_loss, val_loss}")
    ap.add_argument("--speed_json", default=None, help="Optional JSON with params_m, gflops, latency_ms, fps, device")
    ap.add_argument("--pred_class_names", nargs="+", default=None,
                    help="Class names in the order of the model's own category ids (if not canonical)")
    ap.add_argument("--pred_zero_based", action="store_true", help="Model category ids start at 0 (with --pred_class_names)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    with open(args.split, "r", encoding="utf-8") as f:
        split = json.load(f)
    names = split[args.subset]
    gt = build_coco_gt(args.xml, names)
    dets = load_predictions(args.pred, gt, args.pred_class_names, args.pred_zero_based)
    print(f"{args.model_name}: {len(gt['images'])} images, {len(gt['annotations'])} GT instances, {len(dets)} predictions")

    class_conf = None
    if args.class_conf:
        with open(args.class_conf, "r", encoding="utf-8") as f:
            class_conf = {int(k): float(v) for k, v in json.load(f).get("optimal_thresholds", {}).items()}

    res = {"n_images": len(gt["images"]), "n_gt": len(gt["annotations"])}
    res["box_coco"], res["box_per_class"] = run_cocoeval(gt, dets, "bbox")
    res["mask_coco"], res["mask_per_class"] = run_cocoeval(gt, dets, "segm")
    res["box_match"] = match_metrics(gt, dets, "bbox", args.iou, args.conf, class_conf)
    res["mask_match"] = match_metrics(gt, dets, "segm", args.iou, args.conf, class_conf)

    if args.history and os.path.exists(args.history):
        with open(args.history, "r", encoding="utf-8") as f:
            hist = json.load(f)
        vl = [h.get("val_loss") for h in hist if h.get("val_loss") is not None]
        res["loss"] = {"final_train_loss": hist[-1]["train_loss"],
                       "final_val_loss": vl[-1] if vl else None,
                       "min_val_loss": min(vl) if vl else None, "epochs": len(hist)}
        plot_history(hist, os.path.join(args.out, "loss_curves.png"), f"{args.model_name}: loss curves")
    if args.speed_json and os.path.exists(args.speed_json):
        with open(args.speed_json, "r", encoding="utf-8") as f:
            res["speed"] = json.load(f)

    cm = res["mask_match"]["confusion_matrix"]
    tag = f"(score>={args.conf}, IoU>={args.iou})" if not class_conf else f"(calibrated, IoU>={args.iou})"
    plot_cm(cm, f"{args.model_name} confusion matrix {tag}", os.path.join(args.out, "confusion_matrix_counts.png"), False)
    plot_cm(cm, f"{args.model_name} confusion matrix (%) {tag}", os.path.join(args.out, "confusion_matrix_normalized.png"), True)

    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"model_name": args.model_name, "subset": args.subset, "iou": args.iou, "conf": args.conf,
                   "class_conf": class_conf, **res}, f, indent=2)
    rows = write_reports(args.out, res, args)

    print("\n" + "=" * 64)
    print(f"  {args.model_name} | {args.subset.upper()} | {res['n_images']} images | {res['n_gt']} GT")
    print("=" * 64)
    for a, b, c in rows:
        print(f"  {a:>2}. {b:36s} {c}")
    print("-" * 64)
    print(f"  {'class':16s} {'P':>7s} {'R':>7s} {'F1':>7s} {'Dice':>7s} {'AP50':>7s}")
    for c in CLASS_ORDER:
        m = res["mask_match"]["per_class"][c]
        print(f"  {c:16s} {m['precision']*100:6.1f}% {m['recall']*100:6.1f}% {m['f1']*100:6.1f}% "
              f"{m['mean_tp_dice']*100:6.1f}% {res['mask_per_class'][c]['ap50']*100:6.1f}%")
    print(f"\nSaved REPORT.md, metrics.json, per_class_metrics.csv and confusion matrices to: {args.out}")


if __name__ == "__main__":
    main()
