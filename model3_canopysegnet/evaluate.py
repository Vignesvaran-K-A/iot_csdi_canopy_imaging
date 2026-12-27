"""Score one model on the shared test images, then rebuild the table that compares all models.

Every model must be scored with this file, on results/groundtruth_test_coco.json.

  python evaluate.py --name "CanopySeg-Net F" --out results/canopysegnet_F \
      --pred results/canopysegnet_F/predictions_test_coco.json --conf 0.60 \
      --params-m 19.78 --size-mb 79.6 --ms 180

Predictions are a COCO results list: [{"image_id" or "file_name", "category_id", "score", "segmentation" (RLE), "bbox" [x,y,w,h]}, ...]
category_id: 1 leaf, 2 flower, 3 bud, 4 pre_mature_pod, 5 mature_pod, 6 post_mature_pod
Masks must be 4608 x 3456, the size of the original images. Keep low-score predictions too (0.001 and up): mAP needs them.

--conf must be chosen on the VALIDATION images. Give it directly, or let --val-gt and --val-pred choose the one with the best F1.
--csdi is an optional CSV with the columns image,true,pred (one CSDI value per image).
"""
import argparse, contextlib, copy, csv, glob, json, os
from collections import defaultdict

import numpy as np
from pycocotools import mask as MU
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

CLASSES = ["leaf", "flower", "bud", "pre_mature_pod", "mature_pod", "post_mature_pod"]


def load(gt_file, pred_file):
    gt, preds = json.load(open(gt_file)), json.load(open(pred_file))
    ids = {os.path.basename(i["file_name"]): i["id"] for i in gt["images"]}
    size = {i["id"]: [i["height"], i["width"]] for i in gt["images"]}
    for p in preds:
        if "file_name" in p:
            name = os.path.basename(p["file_name"])
            if name not in ids:
                raise SystemExit(f"{name} is not a test image.")
            p["image_id"] = ids[name]
        if p["image_id"] not in size:
            raise SystemExit(f"image_id {p['image_id']} is not in the ground truth. Use file_name instead.")
        if list(p["segmentation"]["size"]) != size[p["image_id"]]:
            raise SystemExit(f"Mask size {p['segmentation']['size']} should be {size[p['image_id']]} (height, width).")
        if not 1 <= p["category_id"] <= 6:
            raise SystemExit("category_id must be 1 to 6.")
    empty = len(size) - len({p["image_id"] for p in preds})
    if empty:
        print(f"WARNING: {empty} of {len(size)} test images have no predictions at all.")
    return gt, preds


def average_precision(gt, preds):
    """COCO mask AP. Returns mAP50, mAP50-95 and both per class."""
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        g = COCO(); g.dataset = copy.deepcopy(gt); g.createIndex()
        e = COCOeval(g, g.loadRes(copy.deepcopy(preds)), "segm")
        e.evaluate(); e.accumulate()
    pr = e.eval["precision"][:, :, :, 0, -1]
    mean = lambda a: float(a[a > -1].mean()) if (a > -1).any() else float("nan")
    a50, a = [mean(pr[0, :, c]) for c in range(6)], [mean(pr[:, :, c]) for c in range(6)]
    return float(np.nanmean(a50)), float(np.nanmean(a)), a50, a


def drop_duplicates(ps, thr=0.6):
    """Keep the best-scoring prediction where boxes overlap, whatever the class."""
    keep = []
    for p in sorted(ps, key=lambda p: -p["score"]):
        if not keep or MU.iou([p["bbox"]], [k["bbox"] for k in keep], [0] * len(keep)).max() <= thr:
            keep.append(p)
    return keep


def match(gt, preds, conf):
    """One-to-one matching at mask IoU >= 0.5. Rows = truth (+ background), columns = prediction (+ missed)."""
    cm, dice, P, G = np.zeros((7, 7), int), [[] for _ in range(6)], defaultdict(list), defaultdict(list)
    for p in preds:
        if p["score"] >= conf:
            P[p["image_id"]].append(p)
    for g in gt["annotations"]:
        G[g["image_id"]].append(g)
    kept = {}
    for im in gt["images"]:
        ps, gs, used = drop_duplicates(P[im["id"]]), G[im["id"]], set()
        kept[im["id"]] = ps
        M = np.asarray(MU.iou([p["segmentation"] for p in ps], [g["segmentation"] for g in gs], [0] * len(gs))) if ps and gs else None
        for i, p in enumerate(ps):
            c = [] if M is None else [j for j in range(len(gs)) if j not in used and M[i, j] >= 0.5]
            if not c:
                cm[6, p["category_id"] - 1] += 1
                continue
            j = max(c, key=lambda j: (gs[j]["category_id"] == p["category_id"], M[i, j]))
            used.add(j)
            t = gs[j]["category_id"] - 1
            cm[t, p["category_id"] - 1] += 1
            if t == p["category_id"] - 1:
                dice[t].append(2 * M[i, j] / (1 + M[i, j]))
        for j, g in enumerate(gs):
            if j not in used:
                cm[g["category_id"] - 1, 6] += 1
    return cm, dice, kept


def prf(tp, n_pred, n_true):
    p, r = tp / max(1, n_pred), tp / max(1, n_true)
    return float(p), float(r), float(2 * p * r / max(1e-9, p + r))


def total_prf(cm):
    return prf(np.trace(cm[:6, :6]), cm[:, :6].sum(), cm[:6].sum())


def plot_confusion(cm, name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    lab = ["Leaf", "Flower", "Bud", "Pre-mature\npod", "Mature\npod", "Post-mature\npod"]
    share = cm / np.maximum(1, cm.sum(1, keepdims=True))
    fig, ax = plt.subplots(figsize=(8, 6.6))
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            if (i, j) != (6, 6):
                ax.text(j, i, f"{cm[i, j]}" + (f"\n{share[i, j]:.0%}" if cm[i, j] else ""), ha="center", va="center", fontsize=9,
                        color="white" if share[i, j] > .55 else "#222")
    ax.set_xticks(range(7), lab + ["Missed"], fontsize=9); ax.set_yticks(range(7), lab + ["Not\nlabelled"], fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(f"{name}: test images, mask IoU at least 0.5\n(percent of each row)", fontsize=11)
    ax.spines[:].set_visible(False); ax.tick_params(length=0)
    fig.tight_layout(); fig.savefig(path, dpi=160); plt.close(fig)


def per_image(gt, kept, path):
    """Count and image share (%) of every organ, true and predicted. This is the input for CSDI."""
    G = defaultdict(list)
    for g in gt["annotations"]:
        G[g["image_id"]].append(g)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["image"] + [f"{k}_{c}_{s}" for c in CLASSES for k in ("true", "pred") for s in ("count", "area_pct")])
        for im in gt["images"]:
            row = [im["file_name"]]
            for c in range(1, 7):
                for src in (G[im["id"]], kept[im["id"]]):
                    m = [a["segmentation"] for a in src if a["category_id"] == c]
                    row += [len(m), round(100 * float(MU.area(MU.merge(m))) / (im["width"] * im["height"]), 4) if m else 0]
            w.writerow(row)


def csdi_errors(path):
    rows = list(csv.DictReader(open(path)))
    t, p = np.array([float(r["true"]) for r in rows]), np.array([float(r["pred"]) for r in rows])
    return dict(csdi_rmse=float(np.sqrt(((p - t) ** 2).mean())), csdi_mae=float(np.abs(p - t).mean()),
                csdi_r2=float(1 - ((p - t) ** 2).sum() / max(1e-12, ((t - t.mean()) ** 2).sum())), csdi_images=len(rows))


def rebuild_comparison(root):
    ms = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(root, "*", "metrics.json")))]
    cols = [("Mask mAP@50", "mask_mAP50"), ("Mask mAP@50:95", "mask_mAP50_95"), ("Precision", "precision"), ("Recall", "recall"),
            ("F1", "f1"), ("Dice", "dice"), ("Parameters (M)", "params_M"), ("Model size (MB)", "size_MB"), ("Inference (ms)", "inference_ms"),
            ("CSDI RMSE", "csdi_rmse"), ("CSDI MAE", "csdi_mae"), ("CSDI R2", "csdi_r2")]
    fmt = lambda v, k: "not measured" if v is None else f"{v:.1f}" if k in ("params_M", "size_MB") else f"{v:.0f}" if k == "inference_ms" else f"{v:.3f}"
    with open(os.path.join(root, "comparison.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["Model"] + [c for c, _ in cols])
        w.writerows([m["model"]] + [m.get(k) for _, k in cols] for m in ms)
    with open(os.path.join(root, "comparison.md"), "w") as fh:
        fh.write("| Metric | " + " | ".join(m["model"] for m in ms) + " |\n|---|" + "---|" * len(ms) + "\n")
        for c, k in cols:
            fh.write(f"| {c} | " + " | ".join(fmt(m.get(k), k) for m in ms) + " |\n")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--name", required=True); a.add_argument("--pred", required=True); a.add_argument("--out", required=True)
    a.add_argument("--gt", default="results/groundtruth_test_coco.json")
    a.add_argument("--conf", type=float); a.add_argument("--val-gt"); a.add_argument("--val-pred")
    a.add_argument("--params-m", type=float); a.add_argument("--size-mb", type=float); a.add_argument("--ms", type=float); a.add_argument("--csdi")
    a = a.parse_args()
    if a.conf is None:
        if not (a.val_gt and a.val_pred):
            raise SystemExit("Give --conf, or --val-gt and --val-pred to choose it on the validation images.")
        vg, vp = load(a.val_gt, a.val_pred)
        a.conf = float(max(np.arange(0.1, 0.96, 0.05), key=lambda t: total_prf(match(vg, vp, t)[0])[2]))
    gt, preds = load(a.gt, a.pred)
    os.makedirs(a.out, exist_ok=True)
    m50, m, a50, a95 = average_precision(gt, preds)
    cm, dice, kept = match(gt, preds, a.conf - 1e-9)
    P, R, F = total_prf(cm)
    r = dict(model=a.name, confidence=round(a.conf, 3), test_images=len(gt["images"]), test_organs=len(gt["annotations"]),
             mask_mAP50=m50, mask_mAP50_95=m, precision=P, recall=R, f1=F, dice=float(np.mean(sum(dice, []) or [0])),
             params_M=a.params_m, size_MB=a.size_mb, inference_ms=a.ms, csdi_rmse=None, csdi_mae=None, csdi_r2=None)
    if a.csdi:
        r.update(csdi_errors(a.csdi))
    json.dump(r, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    with open(os.path.join(a.out, "per_class.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["class", "true_organs", "precision", "recall", "f1", "dice", "mask_AP50", "mask_AP50_95"])
        for c, n in enumerate(CLASSES):
            w.writerow([n, cm[c].sum()] + [round(v, 3) for v in (*prf(cm[c, c], cm[:, c].sum(), cm[c].sum()),
                                                                float(np.mean(dice[c])) if dice[c] else float("nan"), a50[c], a95[c])])
    with open(os.path.join(a.out, "confusion_matrix.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["true \\ predicted"] + CLASSES + ["missed"])
        w.writerows([n] + row.tolist() for n, row in zip(CLASSES + ["not_labelled"], cm))
    plot_confusion(cm, a.name, os.path.join(a.out, "confusion_matrix.png"))
    per_image(gt, kept, os.path.join(a.out, "per_image.csv"))
    rebuild_comparison(os.path.dirname(os.path.normpath(a.out)) or ".")
    print(json.dumps(r, indent=1)); print(open(os.path.join(a.out, "per_class.csv")).read())


if __name__ == "__main__":
    main()
