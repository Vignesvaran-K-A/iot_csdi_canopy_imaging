"""
Hybrid CNN-Transformer pyramid instance segmentation for Lady's finger canopy images.
Reads CVAT for images 1.1 XML (polygons) directly. No COCO file is created.

Usage:
  python train.py split --xml annotations.xml --img_dir images_hsie --out runs/hsie
  python train.py train --xml annotations.xml --img_dir images_hsie --out runs/hsie
  python train.py test  --xml annotations.xml --img_dir images_hsie --out runs/hsie

Ablations (change --out each time):
  --no_transformer   remove the transformer block
  --no_dual          remove the dual-scale mask refinement branch
  --rgb              use RGB images (point --img_dir to RGB folder) and enable colour jitter
"""
import argparse, json, math, random, os
import xml.etree.ElementTree as ET
from collections import OrderedDict
import numpy as np
from PIL import Image, ImageDraw
import torch, torch.nn as nn, torch.nn.functional as F
import torchvision
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor
from torchvision.ops import FeaturePyramidNetwork, MultiScaleRoIAlign
from torchvision.ops.feature_pyramid_network import LastLevelMaxPool

CLASSES = ["leaf", "bud", "flower", "pre_mature_pod", "mature_pod", "post_mature_pod"]
ALIASES = {
    "premature_pod": "pre_mature_pod",
    "postmature_pod": "post_mature_pod",
    "pre_mature": "pre_mature_pod",
    "premature": "pre_mature_pod",
    "mature": "mature_pod",
    "post_mature": "post_mature_pod",
    "postmature": "post_mature_pod",
}
NC = len(CLASSES)


def norm_label(s):
    s = s.strip().lower().replace("-", "_").replace(" ", "_")
    return ALIASES.get(s, s)


# ----------------------------------------------------------------------------
# CVAT XML parsing
# ----------------------------------------------------------------------------
def load_records(xml_path, img_dir):
    files = {}
    for root_dir, _, fs in os.walk(img_dir):
        for f in fs:
            if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                files[os.path.splitext(f)[0]] = os.path.join(root_dir, f)
    records, missing, unknown = [], [], set()
    for img in ET.parse(xml_path).getroot().iter("image"):
        name = img.get("name")
        stem = os.path.splitext(os.path.basename(name))[0]
        if stem not in files:
            missing.append(name)
            continue
        polys = []
        for p in img.iter("polygon"):
            lab = norm_label(p.get("label"))
            if lab not in CLASSES:
                unknown.add(p.get("label"))
                continue
            pts = np.array([[float(v) for v in q.split(",")] for q in p.get("points").split(";")])
            if len(pts) >= 3:
                polys.append((CLASSES.index(lab), pts))
        records.append({"name": name, "path": files[stem], "w": int(img.get("width")),
                        "h": int(img.get("height")), "polys": polys})
    if missing:
        print(f"WARNING: {len(missing)} XML images not found in img_dir, e.g. {missing[:3]}")
    if unknown:
        print(f"WARNING: unknown labels skipped: {unknown}")
    print(f"Loaded {len(records)} images")
    return records


def count_classes(recs):
    c = np.zeros(NC, dtype=int)
    for r in recs:
        for k, _ in r["polys"]:
            c[k] += 1
    return c


def make_splits(records, block=6, tries=3000):
    """Block split: consecutive images (same sweep/session) stay in the same split.
    Random search picks the split where val and test both have the most instances of the rarest class."""
    recs = sorted(records, key=lambda r: r["name"])
    blocks = [recs[i:i + block] for i in range(0, len(recs), block)]
    bc = np.array([count_classes(b) for b in blocks])
    n = len(recs)
    best_score, best = -1, None
    for s in range(tries):
        order = np.random.RandomState(s).permutation(len(blocks))
        tr, va, te, seen = [], [], [], 0
        for bi in order:
            (tr if seen < 0.70 * n else va if seen < 0.85 * n else te).append(bi)
            seen += len(blocks[bi])
        score = min(bc[va].sum(0).min(), bc[te].sum(0).min())
        if score > best_score:
            best_score, best = score, (tr, va, te)
    out = {}
    for key, idx in zip(["train", "val", "test"], best):
        out[key] = [r["name"] for bi in idx for r in blocks[bi]]
        m = {r["name"]: r for r in recs}
        print(key, len(out[key]), "images, class counts", dict(zip(CLASSES, count_classes([m[x] for x in out[key]]))))
    print("Rarest class count in val/test:", best_score)
    if best_score < 10:
        print("WARNING: val or test has very few instances of some class. Metrics for that class will be noisy.")
    return out


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class CanopyDS(torch.utils.data.Dataset):
    def __init__(self, records, train, max_side=1280, rgb=False):
        self.r, self.train, self.max_side, self.rgb = records, train, max_side, rgb
        self.jitter = torchvision.transforms.ColorJitter(0.3, 0.3, 0.2, 0.02)

    def __len__(self):
        return len(self.r)

    def __getitem__(self, i):
        r = self.r[i]
        img = Image.open(r["path"]).convert("RGB")
        W0, H0 = img.size
        s = min(1.0, self.max_side / max(W0, H0))
        W, H = int(round(W0 * s)), int(round(H0 * s))
        if s < 1.0:
            img = img.resize((W, H), Image.BILINEAR)
        sx, sy = W / r["w"], H / r["h"]
        masks, labels, boxes = [], [], []
        for c, pts in r["polys"]:
            m = Image.new("L", (W, H), 0)
            ImageDraw.Draw(m).polygon([(x * sx, y * sy) for x, y in pts], fill=1)
            m = np.array(m, dtype=np.uint8)
            ys, xs = np.where(m)
            if len(xs) < 16:
                continue
            masks.append(m)
            labels.append(c + 1)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
        x = torch.from_numpy(np.array(img)).permute(2, 0, 1).float() / 255.0
        if masks:
            masks = torch.from_numpy(np.stack(masks))
            boxes = torch.tensor(boxes, dtype=torch.float32)
            labels = torch.tensor(labels, dtype=torch.int64)
        else:
            masks = torch.zeros((0, H, W), dtype=torch.uint8)
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
        if self.train:
            if random.random() < 0.5:
                x, masks = x.flip(-1), masks.flip(-1)
                if len(boxes):
                    boxes = torch.stack([W - boxes[:, 2], boxes[:, 1], W - boxes[:, 0], boxes[:, 3]], 1)
            if random.random() < 0.5:
                x, masks = x.flip(-2), masks.flip(-2)
                if len(boxes):
                    boxes = torch.stack([boxes[:, 0], H - boxes[:, 3], boxes[:, 2], H - boxes[:, 1]], 1)
            if self.rgb:
                x = self.jitter(x)
        return x, {"boxes": boxes, "labels": labels, "masks": masks}


def rfs_weights(recs, t=0.3):
    """Repeat factor sampling: images with rare classes are drawn more often."""
    n = len(recs)
    freq = np.zeros(NC)
    for r in recs:
        for c in set(c for c, _ in r["polys"]):
            freq[c] += 1
    freq /= n
    rc = np.maximum(1.0, np.sqrt(t / np.maximum(freq, 1e-6)))
    return [max([rc[c] for c, _ in r["polys"]] or [1.0]) for r in recs]


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def pos2d(h, w, dim, device):
    y, x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    om = 1.0 / (10000 ** (torch.arange(dim // 4, device=device) / (dim // 4)))
    ox, oy = x.flatten()[:, None] * om[None], y.flatten()[:, None] * om[None]
    return torch.cat([ox.sin(), ox.cos(), oy.sin(), oy.cos()], 1)


class GlobalBlock(nn.Module):
    """2 transformer layers on the lowest-resolution map. Zero-init output so it starts as identity."""
    def __init__(self, c_in, d=256, layers=2, heads=8):
        super().__init__()
        self.down, self.up = nn.Conv2d(c_in, d, 1), nn.Conv2d(d, c_in, 1)
        layer = nn.TransformerEncoderLayer(d, heads, d * 4, 0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        B, _, H, W = x.shape
        t = self.down(x).flatten(2).transpose(1, 2)
        t = t + pos2d(H, W, t.shape[-1], x.device).to(t.dtype)
        t = self.enc(t).transpose(1, 2).reshape(B, -1, H, W)
        return x + self.up(t)


class HybridBackbone(nn.Module):
    def __init__(self, use_transformer=True, pretrained=True):
        super().__init__()
        w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1 if pretrained else None
        f = torchvision.models.convnext_tiny(weights=w).features
        self.s1 = nn.Sequential(f[0], f[1])   # stride 4,  96 ch
        self.s2 = nn.Sequential(f[2], f[3])   # stride 8,  192 ch
        self.s3 = nn.Sequential(f[4], f[5])   # stride 16, 384 ch
        self.s4 = nn.Sequential(f[6], f[7])   # stride 32, 768 ch
        self.glob = GlobalBlock(768) if use_transformer else nn.Identity()
        self.fpn = FeaturePyramidNetwork([96, 192, 384, 768], 256, extra_blocks=LastLevelMaxPool())
        self.out_channels = 256

    def forward(self, x):
        c2 = self.s1(x); c3 = self.s2(c2); c4 = self.s3(c3); c5 = self.glob(self.s4(c4))
        return self.fpn(OrderedDict([("0", c2), ("1", c3), ("2", c4), ("3", c5)]))


def cbr(i, o, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d), nn.GroupNorm(32, o), nn.ReLU(inplace=True))


class DualScaleMaskHead(nn.Module):
    """Fine branch at 28x28 for sharp boundaries, coarse branch at 14x14 for shape context."""
    def __init__(self, c=256, dual=True):
        super().__init__()
        self.dual = dual
        if dual:
            self.fine = nn.Sequential(cbr(c, c), cbr(c, c))
            self.coarse = nn.Sequential(cbr(c, c), cbr(c, c, 2))
            self.fuse = nn.Sequential(nn.Conv2d(2 * c, c, 1), nn.ReLU(inplace=True), cbr(c, c))
        else:
            self.fine = nn.Sequential(cbr(c, c), cbr(c, c), cbr(c, c), cbr(c, c))

    def forward(self, x):
        f = self.fine(x)
        if not self.dual:
            return f
        co = F.interpolate(self.coarse(F.avg_pool2d(x, 2)), size=f.shape[-2:], mode="bilinear", align_corners=False)
        return self.fuse(torch.cat([f, co], 1))


def build_model(use_transformer=True, dual=True, pretrained=True):
    anchors = AnchorGenerator(((16,), (32,), (64,), (128,), (256,)), ((0.5, 1.0, 2.0),) * 5)
    return MaskRCNN(
        HybridBackbone(use_transformer, pretrained), num_classes=None,
        rpn_anchor_generator=anchors,
        box_predictor=FastRCNNPredictor(1024, NC + 1),
        mask_roi_pool=MultiScaleRoIAlign(["0", "1", "2", "3"], 28, 2),   # 28x28 RoI features
        mask_head=DualScaleMaskHead(256, dual),
        mask_predictor=MaskRCNNPredictor(256, 256, NC + 1),               # upsamples to 56x56 masks
        min_size=(640, 704, 768, 832, 896), max_size=1152,                # scale jitter in training
        image_mean=[0.485, 0.456, 0.406], image_std=[0.229, 0.224, 0.225],
        box_detections_per_img=200)


# ----------------------------------------------------------------------------
# Evaluation (COCO metrics computed in memory from the CVAT polygons)
# ----------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, ds, dev, verbose=True):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import pycocotools.mask as mu
    model.eval()
    gt = {"images": [], "annotations": [], "categories": [{"id": i + 1, "name": n} for i, n in enumerate(CLASSES)]}
    dets, aid = [], 1
    for i in range(len(ds)):
        x, t = ds[i]
        H, W = x.shape[-2:]
        gt["images"].append({"id": i, "height": H, "width": W})
        for m, l in zip(t["masks"].numpy(), t["labels"].numpy()):
            rle = mu.encode(np.asfortranarray(m)); rle["counts"] = rle["counts"].decode()
            gt["annotations"].append({"id": aid, "image_id": i, "category_id": int(l), "segmentation": rle,
                                      "area": float(mu.area(rle)), "bbox": [float(v) for v in mu.toBbox(rle)], "iscrowd": 0})
            aid += 1
        out = model([x.to(dev)])[0]
        pm = (out["masks"][:, 0] > 0.5).cpu().numpy().astype(np.uint8)
        for m, l, s in zip(pm, out["labels"].cpu().numpy(), out["scores"].cpu().numpy()):
            rle = mu.encode(np.asfortranarray(m)); rle["counts"] = rle["counts"].decode()
            dets.append({"image_id": i, "category_id": int(l), "segmentation": rle, "score": float(s)})
    res = {"mAP": 0.0, "AP50": 0.0, "AP75": 0.0, "per_class": {}}
    if not dets:
        return res
    c = COCO(); c.dataset = gt; c.createIndex()
    E = COCOeval(c, c.loadRes(dets), "segm")
    E.evaluate(); E.accumulate(); E.summarize()
    res.update(mAP=float(E.stats[0]), AP50=float(E.stats[1]), AP75=float(E.stats[2]))
    p = E.eval["precision"]  # T,R,K,A,M
    for k, n in enumerate(CLASSES):
        a = p[:, :, k, 0, 2]; b = p[0, :, k, 0, 2]
        res["per_class"][n] = {"AP": float(a[a > -1].mean()) if (a > -1).any() else float("nan"),
                               "AP50": float(b[b > -1].mean()) if (b > -1).any() else float("nan")}
    if verbose:
        print("Per-class (mask):")
        for n, v in res["per_class"].items():
            print(f"  {n:16s} AP {v['AP']:.3f}  AP50 {v['AP50']:.3f}")
    return res


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def collate(b):
    return tuple(zip(*b))


def pick(records, names):
    s = set(names)
    return [r for r in records if r["name"] in s]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["split", "train", "test"])
    ap.add_argument("--xml", required=True)
    ap.add_argument("--img_dir", required=True)
    ap.add_argument("--out", default="runs/exp")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=2)
    ap.add_argument("--max_side", type=int, default=1280)
    ap.add_argument("--lr_head", type=float, default=2e-4)
    ap.add_argument("--lr_backbone", type=float, default=5e-5)
    ap.add_argument("--freeze_epochs", type=int, default=3)
    ap.add_argument("--eval_every", type=int, default=5)
    ap.add_argument("--no_transformer", action="store_true")
    ap.add_argument("--no_dual", action="store_true")
    ap.add_argument("--rgb", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = load_records(a.xml, a.img_dir)
    split_file = os.path.join(a.out, "splits.json")

    if a.mode == "split":
        json.dump(make_splits(records), open(split_file, "w"), indent=1)
        print("Saved", split_file)
        return
    split = json.load(open(split_file))

    if a.mode == "test":
        ck = torch.load(os.path.join(a.out, "best.pt"), map_location=dev, weights_only=False)
        model = build_model(ck["cfg"]["tr"], ck["cfg"]["dual"], pretrained=False).to(dev)
        model.load_state_dict(ck["model"])
        res = evaluate(model, CanopyDS(pick(records, split["test"]), False, a.max_side, a.rgb), dev)
        json.dump(res, open(os.path.join(a.out, "test_metrics.json"), "w"), indent=1)
        return

    tr_recs, va_recs = pick(records, split["train"]), pick(records, split["val"])
    tr_ds = CanopyDS(tr_recs, True, a.max_side, a.rgb)
    va_ds = CanopyDS(va_recs, False, a.max_side, a.rgb)
    sampler = torch.utils.data.WeightedRandomSampler(rfs_weights(tr_recs), len(tr_recs), replacement=True)
    dl = torch.utils.data.DataLoader(tr_ds, batch_size=a.bs, sampler=sampler, num_workers=2, collate_fn=collate)

    cfg = {"tr": not a.no_transformer, "dual": not a.no_dual}
    model = build_model(cfg["tr"], cfg["dual"]).to(dev)
    bb = nn.ModuleList([model.backbone.s1, model.backbone.s2, model.backbone.s3, model.backbone.s4])
    bb_ids = {id(p) for p in bb.parameters()}
    rest = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.AdamW([{"params": list(bb.parameters()), "lr": a.lr_backbone},
                             {"params": rest, "lr": a.lr_head}], weight_decay=0.05)
    total, warm = a.epochs * len(dl), 100
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(it, total) / total)))
    amp = dev.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    best, log = -1.0, []

    for ep in range(a.epochs):
        for p in bb.parameters():
            p.requires_grad = ep >= a.freeze_epochs
        model.train()
        tot = 0.0
        for imgs, tgs in dl:
            imgs = [i.to(dev) for i in imgs]
            tgs = [{k: v.to(dev) for k, v in t.items()} for t in tgs]
            with torch.autocast(device_type=dev.type, enabled=amp):
                loss = sum(model(imgs, tgs).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item()
        msg = f"epoch {ep + 1}/{a.epochs} loss {tot / len(dl):.4f}"
        if (ep + 1) % a.eval_every == 0 or ep + 1 == a.epochs:
            r = evaluate(model, va_ds, dev, verbose=False)
            msg += f" | val mask mAP {r['mAP']:.3f} AP50 {r['AP50']:.3f}"
            log.append({"epoch": ep + 1, **r})
            if r["mAP"] > best:
                best = r["mAP"]
                torch.save({"model": model.state_dict(), "cfg": cfg}, os.path.join(a.out, "best.pt"))
                msg += " (saved best)"
        print(msg, flush=True)
    json.dump(log, open(os.path.join(a.out, "val_log.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
