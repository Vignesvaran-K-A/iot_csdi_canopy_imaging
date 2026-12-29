"""
CSDI and harvest status of a new date. Run predict.py on its photos first.

    python harvest/new_date.py --pred predictions_new.json --name 2026-09-28
    python harvest/new_date.py --pred predictions_new.json --name 2026-09-28 --xml labels.xml

--xml is the CVAT export ("CVAT for images 1.1") of the photos labelled by hand. Only those photos are used for the check.
"""
import argparse, json, re, sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "csdi"), str(HERE.parent / "common")]
import csdi as C
import eval_harness as eh
import harvest as H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--xml")
    args = ap.parse_args()
    out = HERE / "results" / args.name
    out.mkdir(parents=True, exist_ok=True)

    pred_file = Path(args.pred)
    images = json.loads(pred_file.with_name(pred_file.stem + "_images.json").read_text(encoding="utf-8"))
    images = [{**im, "id": i, "stem": eh.stem_of(im["file_name"])} for i, im in enumerate(images, 1)]
    raw = eh.load_predictions(str(pred_file), {"images": images})

    # CSDI uses the confidence limits only, as in csdi.py. The harvest status also drops duplicates, as in harvest.py.
    limits = json.loads((H.MODEL2 / "canopy_model2_attn_deform_maskrcnn_calibration.json").read_text(encoding="utf-8"))["optimal_thresholds"]
    above = [p for p in raw if p["score"] >= float(limits[str(p["category_id"])])]
    counts = H.count_organs(images, H.clean(raw))
    t = pd.DataFrame({"image": [i["file_name"] for i in images], "csdi": C.csdi(images, above, C.ORGANS)}, index=counts.index).join(counts)
    t["status"], t["details"] = counts.apply(H.photo_status, axis=1), counts.apply(H.message, axis=1)
    print(f"{len(t)} photos, mean CSDI {t['csdi'].mean():.2f}%\n\nPhotos in each status:\n{t['status'].value_counts().to_string()}\n")

    if args.xml:
        tree = ET.parse(args.xml)              # accept other spellings, such as pre-maturepod for pre_mature_pod
        plain = {c.replace("_", ""): c for c in eh.CLASS_ORDER}
        for shape in tree.getroot().iter("polygon"):
            name = re.sub(r"[^a-z]", "", shape.get("label").lower())
            if name not in plain:
                raise SystemExit(f"Unknown label: {shape.get('label')}")
            shape.set("label", plain[name])
        args.xml = str(out / "labels_used.xml")
        tree.write(args.xml)
        names = [i.get("name") for i in tree.getroot().iter("image")]
        gt = eh.build_coco_gt(args.xml, names)
        by_stem = {i["stem"]: i for i in images}
        lost = [i["file_name"] for i in gt["images"] if i["stem"] not in by_stem]
        if lost:
            raise SystemExit(f"{len(lost)} labelled photos have no prediction, for example {lost[0]}")
        resized = [i["file_name"] for i in gt["images"] if (i["width"], i["height"]) != (by_stem[i["stem"]]["width"], by_stem[i["stem"]]["height"])]
        if resized:
            raise SystemExit(f"{resized[0]} was labelled at another size than it was predicted. Label the full-size photo.")
        for a in gt["annotations"]:            # use the photo numbers of the predictions
            a["image_id"] = by_stem[next(i["stem"] for i in gt["images"] if i["id"] == a["image_id"])]["id"]
        labelled = [by_stem[i["stem"]] for i in gt["images"]]
        empty = [i["file_name"] for i in labelled if not any(a["image_id"] == i["id"] for a in gt["annotations"])]
        if empty:
            print("These photos have no label at all. Check that this is right:", *empty, sep="\n  ")

        ids = [i["id"] for i in labelled]
        true = H.count_organs(labelled, gt["annotations"]).apply(H.photo_status, axis=1)
        t.loc[ids, "csdi_from_labels"] = C.csdi(labelled, gt["annotations"], C.ORGANS)
        t.loc[ids, "status_from_labels"] = true
        part = t.loc[ids]
        result = {**H.check(true, part["status"]),
                  **{f"CSDI {k}": v for k, v in C.agreement(part["csdi_from_labels"].to_numpy(float), part["csdi"].to_numpy(float)).items()}}
        pd.Series(result, name="value").round(2).to_csv(out / "check.csv", index_label="measure")
        print("Check against the hand labels:")
        for k, v in result.items():
            print(f"  {k:45s} {v:.2f}" if isinstance(v, float) else f"  {k:45s} {v}")
        H.graph(true, part["status"], out / "harvest_status_check.png", f"Harvest status of {len(part)} photos, {args.name}")
    t.to_csv(out / "per_photo.csv", index=False)
    print("\nSaved in:", out)


if __name__ == "__main__":
    main()
