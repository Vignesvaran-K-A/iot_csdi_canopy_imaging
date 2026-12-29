"""
Season summary from the hand labels of all 373 photos: which organs were photographed on each date.

Run from the repository root:  python season/season_summary.py        (results are saved in season/results)

Different plants were photographed each time, so this is a record of the photos and not a growth curve.
"""
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "csdi"), str(HERE.parent / "common")]
import csdi as C
import eval_harness as eh

XML, OUT = HERE.parent / "csdi" / "annotations_all_days.xml", HERE / "results"
NAMES = {"bud": "Bud", "flower": "Flower", "pre_mature_pod": "Pre-mature pod", "mature_pod": "Mature pod", "post_mature_pod": "Post-mature pod"}


def main():
    OUT.mkdir(exist_ok=True)
    gt = eh.build_coco_gt(str(XML), [i.get("name") for i in ET.parse(XML).getroot().iter("image")])
    t = pd.DataFrame(0, index=[i["id"] for i in gt["images"]], columns=list(NAMES))
    for a in gt["annotations"]:
        name = eh.CLASS_ORDER[a["category_id"] - 1]
        if name in NAMES:
            t.loc[a["image_id"], name] += 1
    t["date"] = [re.search(r"_(\d{8})_", i["file_name"])[1] for i in gt["images"]]
    t["csdi"] = C.csdi(gt["images"], gt["annotations"], C.ORGANS)

    g = t.groupby("date")
    share = 100 * g[list(NAMES)].agg(lambda s: (s > 0).mean())          # % of photos with at least one
    table = g[list(NAMES)].sum().add_suffix("_count").join(share.add_suffix("_photos_pct"))
    table.insert(0, "photos", g.size())
    table["mean_csdi_pct"] = g["csdi"].mean()
    table.round(1).to_csv(OUT / "organs_by_date.csv")
    print(table[["photos"] + [f"{n}_photos_pct" for n in NAMES] + ["mean_csdi_pct"]].round(1).to_string(), "\n")

    fig, axes = plt.subplots(5, 1, figsize=(9, 9), sharex=True, sharey=True, layout="constrained")
    x = range(len(share))
    for ax, (key, name) in zip(axes, NAMES.items()):
        bars = ax.bar(x, share[key], color="#1F5FA8", width=.7)
        ax.bar_label(bars, [f"{v:.0f}" if v else "0" for v in share[key]], fontsize=9, padding=2)
        ax.set_title(name, loc="left", fontsize=11); ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_yticks([]); ax.set_ylim(0, 122); ax.tick_params(axis="x", length=0)
    month = {"08": "Aug", "09": "Sep", "10": "Oct"}
    axes[-1].set_xticks(x, [f"{int(d[6:])} {month[d[4:6]]}\nn = {n}" for d, n in zip(share.index, table["photos"])])
    fig.suptitle("Photos that show each organ (% of the photos of that date)", x=.01, ha="left", fontsize=13)
    fig.savefig(OUT / "organs_by_date.png", dpi=200); plt.close(fig)
    print("Saved in:", OUT)


if __name__ == "__main__":
    main()
