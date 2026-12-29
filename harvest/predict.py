"""
Run the frozen Model 2 on a folder or zip of HSIE photos and save its predictions.
Needs the weights file and is much faster on a GPU.

    python harvest/predict.py --weights canopy_model2_attn_deform_maskrcnn.pth --images processed_day06.zip --out predictions_new.json

Add --check to compare the result with the frozen test predictions. Use it with photos of the test set.
"""
import argparse, io, json, sys, zipfile
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from pycocotools import mask as MU

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "pilot_model_training"), str(HERE.parent / "common")]
import harvest as H
import eval_harness as eh
from export_coco_predictions import mask_to_original_rle        # same mask code as the frozen test run
from model import configure_input_size, get_attention_deformable_maskrcnn

SIZE = (1280, 960)                             # input size used in training
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(weights):
    model = get_attention_deformable_maskrcnn(num_classes=7, pretrained=False)
    model.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True))
    configure_input_size(model, SIZE)
    model.roi_heads.score_thresh, model.roi_heads.detections_per_img = 0.001, 100
    return model.to(DEVICE).eval()


def predict(model, photo, name, size=None):
    """photo = PIL image of the HSIE photo. Returns detections in original pixels."""
    w, h = size or photo.size                  # size: give the result for a photo of this size
    sx, sy = w / SIZE[0], h / SIZE[1]
    photo = photo.convert("RGB")
    if photo.size[0] > 1024:                   # the dataset photos were 1024 x 768 copies, so shrink larger photos first
        photo = photo.resize((1024, 768), Image.BILINEAR)
    x = TF.to_tensor(photo.resize(SIZE, Image.BILINEAR)).to(DEVICE)
    with torch.no_grad():
        out = {k: v.cpu().numpy() for k, v in model([x])[0].items()}
    found = []
    for box, label, score, mask in zip(out["boxes"], out["labels"], out["scores"], out["masks"]):
        x1, y1, x2, y2 = float(box[0]) * sx, float(box[1]) * sy, float(box[2]) * sx, float(box[3]) * sy
        found.append({"image_name": name, "category_id": int(label), "score": round(float(score), 5),
                      "bbox": [round(x1, 2), round(y1, 2), round(x2 - x1, 2), round(y2 - y1, 2)],
                      "segmentation": mask_to_original_rle(mask[0], box, sx, sy, w, h)})
    return found


def photos(source, only=None):
    """HSIE photos in a folder or a zip, sorted by name. Yields (name, PIL image)."""
    source = Path(source)
    good = lambda n: Path(n).stem.lower().endswith("_hsie") and not Path(n).name.startswith(("._", "rank")) \
        and Path(n).suffix.lower() in (".png", ".jpg", ".jpeg") and (only is None or eh.stem_of(n) in only)
    if source.is_dir():
        for p in sorted((p for p in source.rglob("*") if good(p.name)), key=lambda p: p.name):
            yield p.name, Image.open(p)
    else:
        with zipfile.ZipFile(source) as z:
            for n in sorted((n for n in z.namelist() if good(n)), key=lambda n: Path(n).name):
                yield Path(n).name, Image.open(io.BytesIO(z.read(n)))


def same_as_frozen(preds, names):
    """Compare organs above the confidence limits with the frozen test predictions of the same photos."""
    frozen = json.loads((H.MODEL2 / "predictions_test.json").read_text(encoding="utf-8"))
    stems = {eh.stem_of(n) for n in names} & {eh.stem_of(p["image_name"]) for p in frozen}
    if not stems:
        raise SystemExit("None of these photos is in the test set, so there is nothing to compare.")
    pick = lambda ps: H.clean([{**p, "image_id": eh.stem_of(p["image_name"])} for p in ps if eh.stem_of(p["image_name"]) in stems])
    old, new = pick(frozen), pick(preds)
    matched = 0
    for o in old:
        same = [n["segmentation"] for n in new if n["image_id"] == o["image_id"] and n["category_id"] == o["category_id"]]
        matched += bool(same) and MU.iou([o["segmentation"]], same, [0] * len(same)).max() >= 0.9
    ok = matched >= 0.9 * max(len(old), len(new))               # a few borderline organs may change with another software version
    print(f"\nCheck on {len(stems)} test photos: {len(old)} organs in the frozen file, {len(new)} now, {matched} the same")
    print("PASS: this setup agrees with the frozen Model 2 result" if ok else "DIFFERENT: check the weights file before using the results")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--images", required=True, help="folder or zip with *_hsie photos")
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", type=int, metavar="N", help="only run the first N test photos and compare with the frozen file")
    args = ap.parse_args()

    only = None
    if args.check:
        split = json.loads((H.MODEL2 / "common_split.json").read_text(encoding="utf-8"))["test"]
        only = {eh.stem_of(n) for n in split[:args.check]}
    sizes = {}
    if args.check:                             # the frozen result uses the full photo size
        for p in json.loads((H.MODEL2 / "predictions_test.json").read_text(encoding="utf-8")):
            sizes[eh.stem_of(p["image_name"])] = tuple(p["segmentation"]["size"][::-1])
    model, preds, images = load_model(args.weights), [], []
    print("Running on", DEVICE)
    for name, photo in photos(args.images, only):
        w, h = size = sizes.get(eh.stem_of(name), photo.size)
        preds += predict(model, photo, name, size)
        images.append({"file_name": name, "width": w, "height": h})
        print(f"{len(images):4d}  {name}  file {photo.size[0]} x {photo.size[1]}", flush=True)
    if not images:
        raise SystemExit(f"No *_hsie photos found in {args.images}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(preds), encoding="utf-8")
    out.with_name(out.stem + "_images.json").write_text(json.dumps(images), encoding="utf-8")
    print("Saved:", out)
    if args.check and not same_as_frozen(preds, [i["file_name"] for i in images]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
