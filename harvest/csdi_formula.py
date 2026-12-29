"""CSDI of one photo, with the same limits and formula as csdi/csdi.py."""
import json

from pycocotools import mask as MU

import harvest as H
import eval_harness as eh


def csdi_percent(preds, width, height):
    limits = json.loads((H.MODEL2 / "canopy_model2_attn_deform_maskrcnn_calibration.json").read_text(encoding="utf-8"))["optimal_thresholds"]
    masks = [p["segmentation"] for p in preds
             if eh.CLASS_ORDER[p["category_id"] - 1] in H.STATUS and p["score"] >= float(limits[str(p["category_id"])])]
    return 100 * float(MU.area(MU.merge(masks))) / (width * height) if masks else 0.0
