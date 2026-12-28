"""
Crop shoot density index (CSDI) with the frozen Model 2 (Attention-Deformable Mask R-CNN).

CSDI (%) = 100 x pixels of buds, flowers and pods / pixels of the whole image

Follows the tea shoot density index of Chen et al. (2026), Computers and Electronics in Agriculture 241, 111251, Eq. 1.
Leaf is left out because the paper excludes mature leaves. The paper divides by canopy pixels.
The whole image is used here because the images have no canopy mask.

Run from the repository root:  python csdi/csdi.py        (results are saved in csdi/results)
"""
import hashlib, json, re, sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pycocotools import mask as MU

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "common"))
import eval_harness as eh                      # the project's shared evaluation code

MODEL2, OUT = REPO / "pilot_model_training" / "results_model2_seed42", HERE / "results"
OUT.mkdir(exist_ok=True)
ORGANS = ["flower", "bud", "pre_mature_pod", "mature_pod", "post_mature_pod"]        # no leaf
GREY, BLUE, ORANGE = "#6B6B6B", "#1F5FA8", "#C8641B"

# The frozen Model 2 result. The script stops if this file is ever changed.
FROZEN_SHA256 = "fbc588802e94a0f577f72bbffaa6c6013c76401f3f83e39a7965eb5899cff072"


# ---------------------------------------------------------------- 1. load
def load():
    pred_file = MODEL2 / "predictions_test.json"
    if hashlib.sha256(pred_file.read_bytes()).hexdigest() != FROZEN_SHA256:
        raise SystemExit("The Model 2 predictions file is not the frozen one.")
    test_images = json.loads((MODEL2 / "common_split.json").read_text(encoding="utf-8"))["test"]
    limits = json.loads((MODEL2 / "canopy_model2_attn_deform_maskrcnn_calibration.json").read_text(encoding="utf-8"))["optimal_thresholds"]
    limits = {int(k): float(v) for k, v in limits.items()}
    gt = eh.build_coco_gt(str(HERE / "annotations_all_days.xml"), test_images)
    # keep only the detections above the confidence limit of their class
    pred = [p for p in eh.load_predictions(str(pred_file), gt) if p["score"] >= limits[p["category_id"]]]
    return gt, pred


# ---------------------------------------------------------------- 2. CSDI
def csdi(images, organs, classes):
    """CSDI of each image. Overlapping masks are joined first, so no pixel is counted twice."""
    ids = {eh.CLASS_ORDER.index(c) + 1 for c in classes}
    values = []
    for im in images:
        masks = [o["segmentation"] for o in organs if o["image_id"] == im["id"] and o["category_id"] in ids]
        organ_pixels = float(MU.area(MU.merge(masks))) if masks else 0.0
        values.append(100 * organ_pixels / (im["width"] * im["height"]))
    return np.array(values)


# ---------------------------------------------------------------- 3. agreement with the hand labels
def agreement(x, y):
    """x = CSDI from hand labels, y = CSDI from Model 2"""
    error = y - x
    return {"labels mean (%)": x.mean(), "model mean (%)": y.mean(), "RMSE (points)": np.sqrt((error ** 2).mean()),
            "MAE (points)": np.abs(error).mean(), "bias (points)": error.mean(),
            "R2": np.corrcoef(x, y)[0, 1] ** 2, "slope": np.polyfit(x, y, 1)[0]}


# ---------------------------------------------------------------- 4. graphs
def save(fig, name):
    fig.savefig(OUT / name, dpi=200)
    plt.close(fig)


def graphs(t, by_date):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False})
    x, y = t["labels"].to_numpy(), t["model"].to_numpy()
    a, top = agreement(x, y), 1.06 * max(t["labels"].max(), t["model"].max())

    fig, ax = plt.subplots(figsize=(5.6, 5.4), layout="constrained")
    m, c = np.polyfit(x, y, 1)
    ax.plot([0, top], [c, c + m * top], color=ORANGE, lw=3, alpha=.6, label=f"Fitted line, slope {m:.2f}")
    ax.plot([0, top], [0, top], "--", color="black", lw=1.1, label="Equal values")
    ax.plot(x, y, "o", ms=6, mew=0, alpha=.75, color=BLUE, label="Test image")
    ax.text(.97, .04, f"RMSE {a['RMSE (points)']:.2f} points\nR² {a['R2']:.2f}, n = {len(x)}", transform=ax.transAxes, ha="right")
    ax.set(xlim=(-.02 * top, top), ylim=(-.02 * top, top), aspect="equal", xlabel="CSDI from hand labels (%)", ylabel="CSDI from Model 2 (%)")
    ax.set_title("CSDI: Model 2 against hand labels", loc="left"); ax.legend(loc="upper left")
    save(fig, "1_csdi_scatter.png")

    s = t.sort_values("labels").reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8.5, 4.4), layout="constrained")
    ax.vlines(s.index + 1, s["labels"], s["model"], color="#BBBBBB", lw=1.2)
    ax.plot(s.index + 1, s["labels"], "s", ms=5, color=GREY, label="Hand labels")
    ax.plot(s.index + 1, s["model"], "o", ms=5, color=BLUE, label="Model 2")
    ax.set(xlabel="Test images, from lowest to highest labelled CSDI", ylabel="CSDI (%)")
    ax.set_title("CSDI of each test image (line length = error)", loc="left"); ax.legend(loc="upper left")
    save(fig, "2_csdi_each_image.png")

    fig, ax = plt.subplots(figsize=(6.6, 4.4), layout="constrained")
    k = np.arange(len(by_date))
    ax.errorbar(k - .1, by_date["labels"], by_date["labels_sd"], fmt="s", ms=7, capsize=3, color=GREY, label="Hand labels")
    ax.errorbar(k + .1, by_date["model"], by_date["model_sd"], fmt="o", ms=7, capsize=3, color=BLUE, label="Model 2")
    ax.set_xticks(k, [f"{d}\nn = {n}" for d, n in zip(by_date.index, by_date["images"])])
    ax.set(xlim=(-.5, len(k) - .5), ylabel="Mean CSDI (%), bars show SD"); ax.set_ylim(bottom=0)
    ax.set_title("Mean CSDI of the test images on each date", loc="left"); ax.legend(loc="upper right")
    save(fig, "3_csdi_by_date.png")


# ---------------------------------------------------------------- run
def main():
    gt, pred = load()
    images, labels = gt["images"], gt["annotations"]
    print(f"Model 2: {len(images)} unseen test images, {len(labels)} labelled organs, {len(pred)} predicted organs\n")

    names = [i["file_name"] for i in images]
    t = pd.DataFrame({"image": names, "date": [re.search(r"_(\d{8})_", n)[1] for n in names],
                      "labels": csdi(images, labels, ORGANS), "model": csdi(images, pred, ORGANS)}).sort_values("image")
    t["error"] = t["model"] - t["labels"]
    t.to_csv(OUT / "csdi_per_image.csv", index=False)

    pods = [c for c in ORGANS if "pod" in c]
    rows = {"CSDI (buds, flowers, pods)": ORGANS, "Flowers only": ["flower"], "Buds only": ["bud"], "All pods": pods}
    result = pd.DataFrame({r: agreement(csdi(images, labels, c), csdi(images, pred, c)) for r, c in rows.items()}).T
    result.to_csv(OUT / "csdi_agreement.csv", index_label="group")
    print(result.round(2).to_string(), "\n")

    by_date = t.groupby("date").agg(images=("image", "size"), labels=("labels", "mean"), labels_sd=("labels", "std"),
                                    model=("model", "mean"), model_sd=("model", "std"))
    by_date.index = [f"{d[6:]}/{d[4:6]}/{d[:4]}" for d in by_date.index]
    by_date.to_csv(OUT / "csdi_by_date.csv", index_label="date")
    print(by_date.round(2).to_string(), "\n")

    graphs(t, by_date)
    print("Saved in:", OUT)


if __name__ == "__main__":
    main()
