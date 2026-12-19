"""
Confusion-Matrix & Per-Class Diagnostic Evaluator for D:\\canopy_model3_hybrid\\train.py.
Uses the exact same splits.json, best.pt, CLASSES order, and CanopyDS without modifying train.py.
"""
import argparse
import csv
import json
import os
import time
import numpy as np
import torch
import torchvision.ops as ops
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train import CLASSES, CanopyDS, build_model, load_records, pick

ALL_LABELS = ["background"] + CLASSES


def box_iou_np(b1, b2):
    if len(b1) == 0 or len(b2) == 0:
        return np.zeros((len(b1), len(b2)), dtype=np.float32)
    x1 = np.maximum(b1[:, None, 0], b2[None, :, 0])
    y1 = np.maximum(b1[:, None, 1], b2[None, :, 1])
    x2 = np.minimum(b1[:, None, 2], b2[None, :, 2])
    y2 = np.minimum(b1[:, None, 3], b2[None, :, 3])
    inter = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    a1 = np.maximum(b1[:, 2] - b1[:, 0], 0.0) * np.maximum(b1[:, 3] - b1[:, 1], 0.0)
    a2 = np.maximum(b2[:, 2] - b2[:, 0], 0.0) * np.maximum(b2[:, 3] - b2[:, 1], 0.0)
    return inter / (a1[:, None] + a2[None, :] - inter + 1e-6)


def plot_cm(cm, title, out_path, normalize=False):
    n = len(CLASSES)
    disp = cm.astype(np.float64)
    if normalize:
        rs = disp.sum(axis=1, keepdims=True)
        disp = np.divide(disp, np.where(rs == 0, 1.0, rs)) * 100.0

    fig, ax = plt.subplots(figsize=(9.5, 8.0))
    im = ax.imshow(disp, cmap="Blues", aspect="auto")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    x_labels = CLASSES + ["Missed (FN)"]
    y_labels = CLASSES + ["Ghost FP (Bg)"]
    ax.set_xticks(range(n + 1))
    ax.set_xticklabels(x_labels, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(range(n + 1))
    ax.set_yticklabels(y_labels, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11, fontweight="bold")
    ax.set_ylabel("Ground Truth Class", fontsize=11, fontweight="bold")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=12)

    thresh = disp.max() * 0.55 if disp.size else 0.0
    for i in range(n + 1):
        for j in range(n + 1):
            val = disp[i, j]
            txt = f"{val:.1f}%" if normalize else f"{int(val)}"
            color = "white" if val > thresh else "black"
            ax.text(j, i, txt, ha="center", va="center", color=color, fontsize=9, fontweight="bold" if i == j and i < n else "normal")

    plt.tight_layout()
    plt.savefig(out_path, dpi=220)
    plt.close(fig)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xml", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--run_dir", default="runs/hsie")
    ap.add_argument("--split", default="test", choices=["val", "test"])
    ap.add_argument("--conf", type=float, default=0.50)
    ap.add_argument("--iou", type=float, default=0.50)
    ap.add_argument("--nms_iou", type=float, default=0.35)
    ap.add_argument("--max_side", type=int, default=1280)
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_records(args.xml, args.img_dir)
    split = json.load(open(os.path.join(args.run_dir, "splits.json"), "r", encoding="utf-8"))
    ds = CanopyDS(pick(records, split[args.split]), False, max_side=args.max_side)

    ckpt_path = os.path.join(args.run_dir, "best.pt")
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    model = build_model(ck["cfg"]["tr"], ck["cfg"]["dual"], pretrained=False).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()

    n = len(CLASSES)
    cm = np.zeros((n + 1, n + 1), dtype=np.int64)
    tp_c = np.zeros(n, dtype=np.int64)
    fp_c = np.zeros(n, dtype=np.int64)
    fn_c = np.zeros(n, dtype=np.int64)
    iou_lists = [[] for _ in range(n)]
    latencies = []

    for i in range(len(ds)):
        x, tgt = ds[i]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = model([x.to(dev)])[0]
        if dev.type == "cuda":
            torch.cuda.synchronize()
        latencies.append((time.perf_counter() - t0) * 1000.0)

        pb = out["boxes"].cpu()
        pl = out["labels"].cpu()
        ps = out["scores"].cpu()
        pm = (out["masks"][:, 0] > 0.5).cpu().numpy().astype(np.uint8)

        keep = ps >= args.conf
        pb, pl, ps, pm = pb[keep], pl[keep], ps[keep], pm[keep.numpy()]
        if len(ps) > 0:
            nms_idx = ops.nms(pb, ps, args.nms_iou)
            pb = pb[nms_idx].numpy()
            pl = pl[nms_idx].numpy()
            ps = ps[nms_idx].numpy()
            pm = pm[nms_idx.numpy()]
        else:
            pb = np.zeros((0, 4), dtype=np.float32)
            pl = np.zeros((0,), dtype=np.int64)
            ps = np.zeros((0,), dtype=np.float32)

        gb = tgt["boxes"].numpy()
        gl = tgt["labels"].numpy()
        gm = tgt["masks"].numpy()

        # Greedy matching by box IoU >= args.iou (sorted by score desc)
        matched_gt = set()
        ious = box_iou_np(pb, gb)
        order = np.argsort(-ps)
        for pi in order:
            p_cls = int(pl[pi]) - 1
            best_gi, best_iou = -1, args.iou - 1e-9
            for gi in range(len(gb)):
                if gi in matched_gt:
                    continue
                if ious[pi, gi] >= best_iou:
                    best_iou = ious[pi, gi]
                    best_gi = gi
            if best_gi >= 0:
                matched_gt.add(best_gi)
                g_cls = int(gl[best_gi]) - 1
                cm[g_cls, p_cls] += 1
                if g_cls == p_cls:
                    tp_c[g_cls] += 1
                    inter = np.logical_and(pm[pi] > 0, gm[best_gi] > 0).sum()
                    union = np.logical_or(pm[pi] > 0, gm[best_gi] > 0).sum()
                    iou_lists[g_cls].append(float(inter) / max(float(union), 1.0))
                else:
                    fp_c[p_cls] += 1
                    fn_c[g_cls] += 1
            else:
                cm[n, p_cls] += 1
                fp_c[p_cls] += 1

        for gi in range(len(gb)):
            if gi not in matched_gt:
                g_cls = int(gl[gi]) - 1
                cm[g_cls, n] += 1
                fn_c[g_cls] += 1

    out_dir = os.path.join(args.run_dir, f"cm_{args.split}")
    os.makedirs(out_dir, exist_ok=True)
    plot_cm(cm, f"Model 3 (ConvNeXt+Transformer) CM Counts — {args.split.upper()} (Conf>={args.conf}, IoU>={args.iou})", os.path.join(out_dir, "confusion_matrix_counts.png"), normalize=False)
    plot_cm(cm, f"Model 3 (ConvNeXt+Transformer) CM (%) — {args.split.upper()} (Conf>={args.conf}, IoU>={args.iou})", os.path.join(out_dir, "confusion_matrix_normalized.png"), normalize=True)

    rows = []
    f1s = []
    for c, cname in enumerate(CLASSES):
        tp, fp, fn = int(tp_c[c]), int(fp_c[c]), int(fn_c[c])
        prec = tp / max(tp + fp, 1) * 100.0
        rec = tp / max(tp + fn, 1) * 100.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        miou = float(np.mean(iou_lists[c]) * 100.0) if iou_lists[c] else 0.0
        f1s.append(f1)
        rows.append([cname, tp + fn, tp, fp, fn, round(prec, 2), round(rec, 2), round(f1, 2), round(miou, 2)])

    with open(os.path.join(out_dir, "per_class_cm_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "gt_count", "tp", "fp", "fn", "precision_pct", "recall_pct", "f1_pct", "mean_tp_mask_iou_pct"])
        w.writerows(rows)

    mean_lat = float(np.mean(latencies)) if latencies else 0.0
    params_m = sum(p.numel() for p in model.parameters()) / 1e6
    summary = {
        "split": args.split,
        "images": len(ds),
        "macro_f1_pct": round(float(np.mean(f1s)), 2),
        "mean_latency_ms": round(mean_lat, 2),
        "fps": round(1000.0 / max(mean_lat, 1e-6), 2),
        "params_millions": round(params_m, 2),
        "weights_mb": round(os.path.getsize(ckpt_path) / (1024 * 1024), 2),
        "confusion_matrix": cm.tolist(),
        "per_class": rows,
    }
    with open(os.path.join(out_dir, "cm_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved Confusion Matrix & metrics to {out_dir}")
    print(f"Params: {params_m:.2f}M | Latency: {mean_lat:.1f} ms ({summary['fps']:.2f} FPS) | Macro-F1: {summary['macro_f1_pct']:.2f}%")
    for r in rows:
        print(f"  {r[0]:16s} GT={r[1]:3d} TP={r[2]:3d} FP={r[3]:3d} FN={r[4]:3d} | P={r[5]:5.1f}% R={r[6]:5.1f}% F1={r[7]:5.1f}% IoU={r[8]:5.1f}%")


if __name__ == "__main__":
    main()
