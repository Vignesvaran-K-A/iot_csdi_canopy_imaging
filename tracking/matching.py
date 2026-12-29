"""
Short-interval matching test: can the same organ be found again in a second photo of the same plant?

Five photo pairs of the same plant, 12 to 37 seconds apart. Outlines are the hand labels.
Three methods are compared, each with and without image alignment:
    greedy   IoU, best overlap first come first served
    hung     IoU + Hungarian algorithm
    hu       IoU + Hu moments + area + Hungarian algorithm

Run from the repository root:  python tracking/matching.py        (results are saved in tracking/results)
"""
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

HERE = Path(__file__).resolve().parent
XML, PAIRS, OUT = HERE.parent / "csdi" / "annotations_all_days.xml", HERE / "pairs", HERE / "results"
W, H, ZOOM = 320, 240, 4                       # preview size; masks are drawn 4 times larger

# Settings. They were fixed before the test and were not tuned.
MIN_IOU = 0.15                                 # smallest overlap that counts as a match
WEIGHTS = {"iou": 0.5, "hu": 0.3, "area": 0.2}
MAX_COST = 0.8

# Same organ in both photos, matched by eye: {number in photo 1: number in photo 2}, numbered in the order of the XML
TRUE = {("20260828_151604", "20260828_151641"): {4: 0, 1: 2, 2: 4, 3: 3, 0: 1},
        ("20260828_152359", "20260828_152412"): {0: 0, 3: 1, 1: 3, 2: 4},
        ("20260902_115251", "20260902_115303"): {1: 3, 2: 4, 4: 1, 3: 2, 5: 5, 0: 0},
        ("20260921_123617", "20260921_123632"): {5: 0, 4: 4, 3: 3, 1: 5, 2: 6},
        ("20261028_144525", "20261028_144545"): {2: 3, 3: 2, 1: 0, 0: 4}}


def read_labels():
    labels = {}
    for im in ET.parse(XML).getroot().iter("image"):
        scale = [W / int(im.get("width")), H / int(im.get("height"))]
        key = re.search(r"\d{8}_\d{6}", im.get("name"))[0]
        labels[key] = [(p.get("label"), np.array([[float(v) for v in q.split(",")] for q in p.get("points").split(";")]) * scale)
                       for p in im.iter("polygon")]
    return labels


def alignment(a, b):
    """Shift, turn and zoom that lays photo a over photo b, from SIFT points and RANSAC."""
    cv2.setRNGSeed(0)
    sift, points = cv2.SIFT_create(2000), []
    for key in (a, b):
        grey = cv2.cvtColor(cv2.imread(str(PAIRS / f"{key}.png")), cv2.COLOR_BGR2GRAY)
        grey[:18, :150] = 0                    # hide the printed date
        points.append(sift.detectAndCompute(grey, None))
    (ka, da), (kb, db) = points
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
    move, _ = cv2.estimateAffinePartial2D(np.float32([ka[m.queryIdx].pt for m in good]),
                                          np.float32([kb[m.trainIdx].pt for m in good]), ransacReprojThreshold=4)
    return move


def mask(outline):
    m = np.zeros((H * ZOOM, W * ZOOM), np.uint8)
    cv2.fillPoly(m, [np.round(outline * ZOOM).astype(np.int32)], 1)
    return m.astype(bool)


def hu(outline):
    v = cv2.HuMoments(cv2.moments(np.round(outline * 100).astype(np.int32).reshape(-1, 1, 2))).ravel()[:4]
    return -np.sign(v) * np.log10(np.abs(v) + 1e-12)


def match(first, second, method):
    iou, cost = np.zeros((len(first), len(second))), np.full((len(first), len(second)), 10.0)
    ma, mb = [mask(o) for _, o in first], [mask(o) for _, o in second]
    for i, (la, oa) in enumerate(first):
        for j, (lb, ob) in enumerate(second):
            if la != lb:
                continue                       # only the same class can match
            iou[i, j] = (ma[i] & mb[j]).sum() / max((ma[i] | mb[j]).sum(), 1)
            if method == "hu":
                a, b = cv2.contourArea(oa.astype(np.float32)), cv2.contourArea(ob.astype(np.float32))
                c = (WEIGHTS["iou"] * (1 - iou[i, j]) + WEIGHTS["hu"] * min(np.abs(hu(oa) - hu(ob)).mean(), 1)
                     + WEIGHTS["area"] * (1 - min(a, b) / max(a, b)))
                cost[i, j] = c if c <= MAX_COST else 10
            elif iou[i, j] >= MIN_IOU:
                cost[i, j] = 1 - iou[i, j]
    if method == "greedy":
        pairs = {}
        for i in range(len(first)):
            free = [(cost[i, j], j) for j in range(len(second)) if cost[i, j] < 10 and j not in pairs.values()]
            if free:
                pairs[i] = min(free)[1]
        return pairs
    return {int(i): int(j) for i, j in zip(*linear_sum_assignment(cost)) if cost[i, j] < 10}


def draw(labels, moved, path):
    colours = ["#ffffff", "#ffd400", "#00e5ff", "#7CFF6B", "#ff9d2e", "#d9b3ff"]
    fig, ax = plt.subplots(len(TRUE), 2, figsize=(9, 17), layout="constrained")
    for r, (a, b) in enumerate(TRUE):
        found = match(moved[a], labels[b], "hung")
        number = [{i: i + 1 for i in found}, {j: i + 1 for i, j in found.items()}]
        for c, key in enumerate((a, b)):
            ax[r, c].imshow(cv2.imread(str(PAIRS / f"{key}.png"))[..., ::-1], extent=(0, W, H, 0)); ax[r, c].set_axis_off()
            ax[r, c].set_title(f"{key[6:8]}/{key[4:6]}/{key[:4]}  {key[9:11]}:{key[11:13]}:{key[13:]}", loc="left", fontsize=11)
            for n, (_, o) in enumerate(labels[key]):
                k = number[c].get(n)
                colour = colours[(k - 1) % 6] if k else "#c0c0c0"
                ax[r, c].add_patch(plt.Polygon(o, fill=False, ec=colour, lw=1.8, ls="-" if k else ":"))
                if k:
                    ax[r, c].text(*(o.min(0) + o.max(0)) / 2, str(k), fontsize=9, ha="center", va="center",
                                  bbox=dict(boxstyle="round,pad=.15", fc=colour, ec="none"))
    fig.savefig(path, dpi=100); plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    labels, moved, rows = read_labels(), {}, []
    for (a, b), true in TRUE.items():
        m = alignment(a, b)
        moved[a] = [(name, o @ m[:, :2].T + m[:, 2]) for name, o in labels[a]]
        for aligned, first in (("no", labels[a]), ("yes", moved[a])):
            for method in ("greedy", "hung", "hu"):
                found = match(first, labels[b], method)
                right = sum(true.get(i) == j for i, j in found.items())
                rows.append({"photo 1": a, "photo 2": b, "aligned": aligned, "method": method,
                             "organs in both": len(true), "correct": right, "wrong": len(found) - right})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "matching_per_pair.csv", index=False)
    total = t.groupby(["method", "aligned"], sort=False)[["organs in both", "correct", "wrong"]].sum()
    total.to_csv(OUT / "matching_total.csv")
    print(total.to_string(), "\n")
    draw(labels, moved, OUT / "same_plant_matching.png")
    print("Saved in:", OUT)


if __name__ == "__main__":
    main()
