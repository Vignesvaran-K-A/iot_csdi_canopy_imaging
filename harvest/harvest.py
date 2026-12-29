"""
Harvest status of okra photos from the organ stages found by the frozen Model 2.

Each flower, bud and pod gets a harvest status from its stage. Each photo gets the most urgent one.
Leaves are not used.

Run from the repository root:
    python harvest/harvest.py                                          54 test images
    python harvest/harvest.py --split val --pred predictions_val.json  55 validation images
    python harvest/harvest.py --new --pred predictions_new.json        new photos without hand labels
"""
import argparse, json, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "common"))
import eval_harness as eh                      # the project's shared evaluation code

MODEL2 = REPO / "pilot_model_training" / "results_model2_seed42"
XML = REPO / "csdi" / "annotations_all_days.xml"

# ---------------------------------------------------------------- 1. settings
# What the label "mature_pod" means in the annotation:
#   "ready"  = the pod is ready to pick          "old" = the pod is already too old to eat
MATURE_POD_MEANS = "ready"

# Flower: studies put the best picking age of okra pods at about 4 to 7 days after flowering or pod set.
STATUS = {"bud": "Not ready", "flower": "Due in 4 to 7 days"}
if MATURE_POD_MEANS == "ready":
    STATUS.update(pre_mature_pod="Harvest soon", mature_pod="Harvest now", post_mature_pod="Overdue")
else:
    STATUS.update(pre_mature_pod="Harvest now", mature_pod="Overdue", post_mature_pod="Overdue")

# Photo status, from least to most urgent. "Harvest due" joins "Harvest now" and "Overdue",
# because Model 2 often confuses mature and post-mature pods.
LEVELS = ["Not ready", "Due in 4 to 7 days", "Harvest soon", "Harvest due"]
ORGANS = list(STATUS)
BOX_OVERLAP = 0.35                             # same duplicate rule as test_model.py (deployed setting)


# ---------------------------------------------------------------- 2. load
def box_iou(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    inter = max(w, 0) * max(h, 0)
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


def clean(preds):
    """Keep detections above the confidence limit of their class, then drop duplicates of the same organ."""
    file = MODEL2 / "canopy_model2_attn_deform_maskrcnn_calibration.json"
    limits = {int(k): float(v) for k, v in json.loads(file.read_text(encoding="utf-8"))["optimal_thresholds"].items()}
    kept = {}
    for p in sorted(preds, key=lambda p: -p["score"]):
        same_photo = kept.setdefault(p["image_id"], [])
        if p["score"] >= limits[p["category_id"]] and all(box_iou(p["bbox"], q["bbox"]) <= BOX_OVERLAP for q in same_photo):
            same_photo.append(p)
    return [p for photo in kept.values() for p in photo]


def load(args):
    if args.new:                               # photos without hand labels
        preds = json.loads(Path(args.pred).read_text(encoding="utf-8"))
        names = {p["image_name"] for p in preds}
        listed = Path(args.pred).with_name(Path(args.pred).stem + "_images.json")     # written by predict.py
        if listed.exists():                    # also keeps photos where nothing was detected
            names |= {i["file_name"] for i in json.loads(listed.read_text(encoding="utf-8"))}
        names = sorted(names)
        ids = {n: i for i, n in enumerate(names)}
        images = [{"id": i, "file_name": n} for n, i in ids.items()]
        return images, None, clean([{**p, "image_id": ids[p["image_name"]]} for p in preds])
    split = json.loads((MODEL2 / "common_split.json").read_text(encoding="utf-8"))[args.split]
    gt = eh.build_coco_gt(str(XML), split)
    return gt["images"], gt["annotations"], clean(eh.load_predictions(args.pred, gt))


# ---------------------------------------------------------------- 3. harvest status
def count_organs(images, organs):
    table = pd.DataFrame(0, index=[i["id"] for i in images], columns=ORGANS)
    for o in organs:
        name = eh.CLASS_ORDER[o["category_id"] - 1]
        if name in STATUS:
            table.loc[o["image_id"], name] += 1
    return table


def photo_status(row):
    """The most urgent status of any organ in the photo."""
    found = {STATUS[c] for c in ORGANS if row[c] > 0}
    if found & {"Harvest now", "Overdue"}:
        return "Harvest due"
    return next((s for s in reversed(LEVELS) if s in found), "Not ready")


def message(row):
    order = ["Overdue", "Harvest now", "Harvest soon", "Due in 4 to 7 days", "Not ready"]
    parts = []
    for s in order:
        n = sum(row[c] for c in ORGANS if STATUS[c] == s)
        if n:
            parts.append(f"{s}: {n}")
    return "; ".join(parts) or "No bud, flower or pod found"


# ---------------------------------------------------------------- 4. check against the hand labels
def check(true, pred):
    due_t, due_p = true == "Harvest due", pred == "Harvest due"
    hit = int((due_t & due_p).sum())
    return {"photos": len(true), "correct status": int((true == pred).sum()), "accuracy (%)": 100 * (true == pred).mean(),
            "accuracy if always the commonest status (%)": 100 * true.value_counts(normalize=True).max(),
            "photos with harvest due": int(due_t.sum()), "found by the model": hit,
            "harvest due recall (%)": 100 * hit / max(due_t.sum(), 1),
            "harvest due precision (%)": 100 * hit / max(due_p.sum(), 1)}


def graph(true, pred, path, title):
    cm = pd.crosstab(true, pred).reindex(index=LEVELS, columns=LEVELS, fill_value=0)
    share = cm.div(cm.sum(axis=1).clip(lower=1), axis=0).to_numpy()
    fig, ax = plt.subplots(figsize=(6.6, 5.2), layout="constrained")
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm.iat[i, j], ha="center", va="center", fontsize=13, color="white" if share[i, j] > .55 else "black")
    names = [s.replace("Due in ", "Due in\n") for s in LEVELS]
    ax.set_xticks(range(4), names); ax.set_yticks(range(4), names)
    ax.set(xlabel="Status from Model 2", ylabel="Status from hand labels")
    ax.set_title(title, loc="left"); ax.spines[:].set_visible(False); ax.tick_params(length=0)
    fig.savefig(path, dpi=200); plt.close(fig)


# ---------------------------------------------------------------- run
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "val"])
    ap.add_argument("--pred", help="Model 2 predictions file")
    ap.add_argument("--new", action="store_true", help="photos without hand labels")
    args = ap.parse_args()
    if args.pred is None:
        if args.new or args.split != "test":
            raise SystemExit("Give the predictions file with --pred")
        args.pred = str(MODEL2 / "predictions_test.json")
    tag = "new" if args.new else args.split
    out = HERE / "results" / tag
    out.mkdir(parents=True, exist_ok=True)

    images, labels, preds = load(args)
    counts = count_organs(images, preds)
    t = pd.DataFrame({"image": [i["file_name"] for i in images]}, index=counts.index).join(counts)
    t["status"] = counts.apply(photo_status, axis=1)
    t["details"] = counts.apply(message, axis=1)

    print(f"mature_pod is read as: {MATURE_POD_MEANS}\n{len(t)} photos\n")
    if labels is not None:
        t["status_from_labels"] = count_organs(images, labels).apply(photo_status, axis=1)
        t["correct"] = t["status"] == t["status_from_labels"]
        result = check(t["status_from_labels"], t["status"])
        pd.Series(result, name="value").round(1).to_csv(out / "harvest_check.csv", index_label="measure")
        for k, v in result.items():
            print(f"{k:45s} {v:.1f}" if isinstance(v, float) else f"{k:45s} {v}")
        print("\n", pd.crosstab(t["status_from_labels"], t["status"]).reindex(index=LEVELS, columns=LEVELS, fill_value=0).to_string(), "\n")
        graph(t["status_from_labels"], t["status"], out / "harvest_status_check.png",
              f"Harvest status of {len(t)} {'test' if tag == 'test' else 'validation'} photos")
    t.sort_values("image").to_csv(out / "harvest_per_photo.csv", index=False)
    print("Saved in:", out)


if __name__ == "__main__":
    main()
