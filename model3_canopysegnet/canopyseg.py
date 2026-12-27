"""CanopySeg-Net: anchor-free instance segmentation for crop canopy images (pure PyTorch).

Ablation steps (each adds one component to the previous one):
  A  RegNetY + FPN P3-P5 + FCOS head + CondInst masks
  B  + BiFPN with P2          C  + DCNv2 + Coordinate Attention on P2/P3
  D  + self-attention on P5   E  + ordinal pod stage      F  + task-aligned assignment
"""
import contextlib, copy, glob, json, math, os, random, shutil, subprocess, sys, time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.utils.data import DataLoader, Dataset, Sampler
from torchvision.ops import DeformConv2d, batched_nms, nms

cv2.setNumThreads(1)
CLASSES = ["leaf", "flower", "bud", "pre_mature_pod", "mature_pod", "post_mature_pod"]
RARE = {1, 5}                       # flower, post_mature_pod (used by Copy-Paste)
ORGAN = [0, 1, 2, 3, 3, 3]          # class -> organ (leaf / flower / bud / pod)
STAGE = [-1, -1, -1, 0, 1, 2]       # class -> pod stage
CACHE_LONG = 1536


def norm_label(s):
    s = s.strip().lower().replace("-", "_").replace(" ", "_")
    return {"pre_mature": "pre_mature_pod", "mature": "mature_pod", "post_mature": "post_mature_pod",
            "premature_pod": "pre_mature_pod", "postmature_pod": "post_mature_pod"}.get(s, s)


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)


# =============================== DATA ===============================
def load_records(root, xml_files=None):
    """Read every CVAT XML under root and find the matching HSIE image for every entry."""
    xmls = xml_files or [p for p in glob.glob(os.path.join(root, "**", "*.xml"), recursive=True)
            if "sample_dataset" not in p.replace("\\", "/")]
    xmls = sorted(xmls, key=os.path.basename)
    if not xmls:
        raise FileNotFoundError(f"No CVAT .xml files found under {root}")
    index = defaultdict(list)
    for d, _, files in os.walk(root):
        if "canopyseg_runs" in d:
            continue
        for f in files:
            stem, ext = os.path.splitext(f)
            if ext.lower() in (".png", ".jpg", ".jpeg") and "hsie" in (os.path.basename(d) + "/" + stem).lower():
                index[stem.lower()].append(os.path.join(d, f))
    entries, unknown, skipped = [], Counter(), Counter()
    for x in xmls:
        for node in ET.parse(x).getroot().findall("image"):
            name = node.attrib["name"].replace("\\", "/")
            polys = []
            for ch in node:
                if ch.tag != "polygon":
                    if ch.tag in ("box", "mask", "polyline", "ellipse", "points"):
                        skipped[ch.tag] += 1
                    continue
                lab = norm_label(ch.attrib["label"])
                if lab not in CLASSES:
                    unknown[ch.attrib["label"]] += 1
                    continue
                pts = np.array([[float(v) for v in p.split(",")] for p in ch.attrib["points"].split(";") if p],
                               np.float32)
                if len(pts) >= 3 and np.ptp(pts[:, 0]) > 1 and np.ptp(pts[:, 1]) > 1:
                    polys.append((CLASSES.index(lab), pts))
            entries.append(dict(name=name, xml=os.path.basename(x), w=int(node.attrib["width"]),
                                h=int(node.attrib["height"]), polys=polys))
    missing = []
    for e in entries:
        stem = os.path.splitext(os.path.basename(e["name"]))[0].lower()
        cands = index.get(stem) or index.get(stem + "_hsie") or []
        day = [p for p in e["name"].split("/") if p.lower().startswith("day")]      # same file name on two days
        exact = [c for c in cands if c.replace("\\", "/").endswith("/" + e["name"])] or \
                [c for c in cands if day and f"/{day[0]}/" in c.replace("\\", "/")]
        e["path"] = (exact or cands or [None])[0]
        if e["path"] is None:
            missing.append(e["name"])
    print(f"{len(xmls)} XML files, {len(entries)} annotated images, {len(missing)} without an HSIE image")
    if missing:
        print("  MISSING (first 5):", missing[:5])
    if unknown:
        print("  UNKNOWN LABELS (ignored):", dict(unknown))
    if skipped:
        print("  NON-POLYGON SHAPES (ignored, export these as polygons):", dict(skipped))
    return entries


def make_split(entries, out_file, reuse=None):
    """Test = the pilot's 15% (same seed-42 rule as pilot train.py). Val = 15% of the rest, balanced on rare classes.
    A split.json that already exists is always reused, so all models can share it."""
    for f in (reuse, out_file):
        if f and os.path.exists(f):
            print("Using existing split:", f)
            return json.load(open(f))
    n = len(entries)
    n_tr = int(0.85 * n)
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(42)).tolist()   # == random_split
    test = {entries[i]["name"] for i in perm[n_tr:]}
    rest = sorted({e["name"] for e in entries} - test)
    count = defaultdict(Counter)
    for e in entries:
        for c, _ in e["polys"]:
            count[e["name"]][c] += 1
    total = Counter()
    for r in rest:
        total.update(count[r])
    rng = random.Random(42)
    rng.shuffle(rest)
    n_val, val, have = max(1, round(0.15 * len(rest))), set(), Counter()
    for c in sorted(range(6), key=lambda c: total[c]):            # rarest class first
        want = round(0.15 * total[c]) if total[c] >= 4 else 0
        for r in rest:
            if have[c] >= want or len(val) >= n_val:
                break
            if r not in val and count[r][c]:
                val.add(r); have.update(count[r])
    for r in rest:
        if len(val) >= n_val:
            break
        val.add(r)
    split = dict(train=sorted(set(rest) - val), val=sorted(val), test=sorted(test))
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    json.dump(split, open(out_file, "w"), indent=1)
    print("New split saved:", out_file)
    return split


def build_data(root, work, reuse_split=None, cache_dir="/content/canopy_cache", xml_files=None):
    """Returns {'train','val','test'} lists of records with images held in RAM (long side <= 1536)."""
    entries = load_records(root, xml_files)
    split = make_split(entries, os.path.join(work, "split.json"), reuse_split)
    where = {n: s for s in ("train", "val", "test") for n in split[s]}
    best = {}
    for e in entries:                                   # an image listed in two XMLs: keep the fuller one
        if e["path"] and (e["name"] not in best or len(e["polys"]) > len(best[e["name"]]["polys"])):
            best[e["name"]] = e
    not_in = [n for n in best if n not in where]
    if not_in:
        print(f"  WARNING: {len(not_in)} images are not in split.json and are ignored. "
              "Delete split.json only if you will retrain ALL models on the new split.")
    os.makedirs(cache_dir, exist_ok=True)
    data, t0 = dict(train=[], val=[], test=[]), time.time()
    todo = [n for n in sorted(best) if n in where]
    for i, n in enumerate(todo):
        e = dict(best[n])
        cf = os.path.join(cache_dir, n.replace("/", "__") + ".npy")
        if os.path.exists(cf):
            img = np.load(cf)
        else:
            img = cv2.imread(e["path"], cv2.IMREAD_COLOR)      # channel order on disk: H, S, Depth
            if img is None:
                print("  unreadable image, skipped:", e["path"]); continue
            if abs(img.shape[1] / img.shape[0] - e["w"] / e["h"]) > 0.02:
                print(f"  WARNING {n}: image is {img.shape[1]}x{img.shape[0]}, XML says {e['w']}x{e['h']}")
            s = min(1.0, CACHE_LONG / max(img.shape[:2]))
            img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
            np.save(cf + ".tmp.npy", img); os.replace(cf + ".tmp.npy", cf)
        k = np.array([img.shape[1] / e["w"], img.shape[0] / e["h"]], np.float32)
        e["img"], e["cpolys"] = img, [(c, p * k) for c, p in e["polys"]]
        data[where[n]].append(e)
        if (i + 1) % 25 == 0:
            print(f"  loaded {i + 1}/{len(todo)} images ({time.time() - t0:.0f}s)")
    print(f"\n{'':18s}" + "".join(f"{s:>8s}" for s in data))
    print(f"{'images':18s}" + "".join(f"{len(v):8d}" for v in data.values()))
    for c, name in enumerate(CLASSES):
        row = [sum(k == c for e in v for k, _ in e["polys"]) for v in data.values()]
        print(f"{name:18s}" + "".join(f"{r:8d}" for r in row) + ("   <-- none to score!" if 0 in row[1:] else ""))
    return data


def channel_stats(recs):
    px = np.concatenate([e["img"][::16, ::16].reshape(-1, 3) for e in recs]).astype(np.float32) / 255
    return px.mean(0).tolist(), (px.std(0) + 1e-3).tolist()


class TrainSet(Dataset):
    def __init__(self, recs, mosaic=0.5, copy_paste=0.5):
        self.recs, self.mosaic, self.cp = recs, mosaic, copy_paste
        self.rare = [(i, j) for i, e in enumerate(recs) for j, (c, _) in enumerate(e["cpolys"]) if c in RARE]

    def __len__(self):
        return len(self.recs)

    def _place(self, e, canvas, masks, labels, region, zoom):
        """Flip + scale + random crop of one image into region (x0,y0,x1,y1) of the canvas."""
        x0, y0, x1, y1 = region
        rw, rh = x1 - x0, y1 - y0
        if rw < 8 or rh < 8:
            return
        ih, iw = e["img"].shape[:2]
        s = min(rw / iw, rh / ih) * zoom
        sl_x, sl_y = rw - iw * s, rh - ih * s
        tx, ty = random.uniform(min(0, sl_x), max(0, sl_x)), random.uniform(min(0, sl_y), max(0, sl_y))
        M = np.array([[s, 0, tx], [0, s, ty]], np.float32)
        if random.random() < 0.5:
            M = np.array([[-s, 0, iw * s + tx], [0, s, ty]], np.float32)
        canvas[y0:y1, x0:x1] = cv2.warpAffine(e["img"], M, (rw, rh), flags=cv2.INTER_LINEAR,
                                              borderValue=(114, 114, 114))
        for c, p in e["cpolys"]:
            m = np.zeros((rh, rw), np.uint8)
            q = p @ M[:, :2].T + M[:, 2]
            cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1)
            kept = int(m.sum())
            full = 0.5 * abs(np.dot(q[:, 0], np.roll(q[:, 1], 1)) - np.dot(q[:, 1], np.roll(q[:, 0], 1)))
            if kept < 12 or kept < 0.15 * full:      # mostly cropped away
                continue
            fm = np.zeros(canvas.shape[:2], np.uint8)
            fm[y0:y1, x0:x1] = m
            masks.append(fm); labels.append(c)

    def _paste(self, canvas, masks, labels, W, H):
        i, j = random.choice(self.rare)
        e = self.recs[i]
        c, p = e["cpolys"][j]
        s = min(W / e["img"].shape[1], H / e["img"].shape[0]) * random.uniform(0.7, 1.3)
        q = p * s
        bw, bh = np.ptp(q[:, 0]), np.ptp(q[:, 1])
        if bw >= W * 0.9 or bh >= H * 0.9 or bw < 4 or bh < 4:
            return
        tx = random.uniform(0, W - bw) - q[:, 0].min()
        ty = random.uniform(0, H - bh) - q[:, 1].min()
        M = np.array([[s, 0, tx], [0, s, ty]], np.float32)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(q + [tx, ty]).astype(np.int32)], 1)
        src = cv2.warpAffine(e["img"], M, (W, H), flags=cv2.INTER_LINEAR)
        canvas[m > 0] = src[m > 0]
        for k in range(len(masks)):
            masks[k] = masks[k] * (1 - m)
        masks.append(m); labels.append(c)

    def __getitem__(self, key):
        i, (W, H) = key
        canvas = np.full((H, W, 3), 114, np.uint8)
        masks, labels = [], []
        if random.random() < self.mosaic:
            cx, cy = int(random.uniform(.35, .65) * W), int(random.uniform(.35, .65) * H)
            ids = [i] + random.choices(range(len(self.recs)), k=3)
            for k, r in zip(ids, [(0, 0, cx, cy), (cx, 0, W, cy), (0, cy, cx, H), (cx, cy, W, H)]):
                self._place(self.recs[k], canvas, masks, labels, r, random.uniform(1.0, 2.0))
        else:
            self._place(self.recs[i], canvas, masks, labels, (0, 0, W, H), random.uniform(0.8, 1.5))
        if self.rare and random.random() < self.cp:
            for _ in range(random.randint(1, 2)):
                self._paste(canvas, masks, labels, W, H)
        boxes, small, labs = [], [], []
        for m, c in zip(masks, labels):
            ys, xs = np.where(m.any(1))[0], np.where(m.any(0))[0]
            if m.sum() < 12 or len(xs) < 3 or len(ys) < 3:
                continue
            f = cv2.resize(m.astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_AREA)
            b = f >= 0.5
            small.append(b if b.any() else f > 0)
            boxes.append([xs[0], ys[0], xs[-1] + 1, ys[-1] + 1]); labs.append(c)
        t = dict(boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                 labels=torch.tensor(labs, dtype=torch.long),
                 masks=torch.from_numpy(np.stack(small)) if small else torch.zeros((0, H // 4, W // 4), dtype=torch.bool))
        return torch.from_numpy(canvas).permute(2, 0, 1), t


class MultiScaleBatches(Sampler):
    """Every batch gets one size; long side 1024-1536 (4:3) for the default base of 1280."""
    def __init__(self, n, bs, base=1280, multiscale=True):
        self.n, self.bs = n, bs
        k = base // 128
        ks = range(max(2, round(k * .8)), round(k * 1.2) + 1) if multiscale else [k]
        self.sizes = [(128 * i, 96 * i) for i in ks]

    def __len__(self):
        return max(1, self.n // self.bs)

    def __iter__(self):
        o = random.sample(range(self.n), self.n)
        while len(o) < self.bs:
            o += o
        for b in range(len(self)):
            size = random.choice(self.sizes)
            yield [(i, size) for i in o[b * self.bs:(b + 1) * self.bs]]


def collate(b):
    return torch.stack([x[0] for x in b]), [x[1] for x in b]


def worker_seed(_):
    s = torch.initial_seed() % 2 ** 31
    random.seed(s); np.random.seed(s); cv2.setNumThreads(1)


# =============================== MODEL ===============================
def gn(c):
    return nn.GroupNorm(16, c)


def conv_gn(i, o, k=3, s=1):
    return nn.Sequential(nn.Conv2d(i, o, k, s, k // 2, bias=False), gn(o), nn.SiLU(inplace=True))


def sep_conv(c):
    return nn.Sequential(nn.Conv2d(c, c, 3, 1, 1, groups=c, bias=False), nn.Conv2d(c, c, 1, bias=False), gn(c),
                         nn.SiLU(inplace=True))


def resize(x, size):
    if x.shape[-2:] == tuple(size):
        return x
    if x.shape[-1] > size[-1]:
        return F.adaptive_max_pool2d(x, size)
    return F.interpolate(x, size=size, mode="nearest")


class Backbone(nn.Module):
    """RegNetY-3.2GF. BatchNorm statistics stay frozen (batches of 2-4 are too small to re-estimate them)."""
    def __init__(self, pretrained=True):
        super().__init__()
        m = torchvision.models.regnet_y_3_2gf(weights="IMAGENET1K_V2" if pretrained else None)
        self.stem, self.stages = m.stem, nn.ModuleList(m.trunk_output.children())
        self.channels = [72, 216, 576, 1512]

    def train(self, mode=True):
        super().train(mode)
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                m.eval()
        return self

    def forward(self, x):
        x, out = self.stem(x), []
        for s in self.stages:
            x = s(x); out.append(x)
        return out


class FPN(nn.Module):
    def __init__(self, n, c):
        super().__init__()
        self.out = nn.ModuleList(conv_gn(c, c) for _ in range(n))

    def forward(self, f):
        f = list(f)
        for i in range(len(f) - 1, 0, -1):
            f[i - 1] = f[i - 1] + resize(f[i], f[i - 1].shape[-2:])
        return [o(x) for o, x in zip(self.out, f)]


class BiFPNLayer(nn.Module):
    def __init__(self, n, c):
        super().__init__()
        self.n = n
        self.td = nn.ModuleList(sep_conv(c) for _ in range(n - 1))
        self.bu = nn.ModuleList(sep_conv(c) for _ in range(n - 1))
        self.w_td = nn.Parameter(torch.ones(n - 1, 2))
        self.w_bu = nn.Parameter(torch.ones(n - 1, 3))

    @staticmethod
    def fuse(w, xs):
        w = F.relu(w); w = w / (w.sum() + 1e-4)
        return sum(a * x for a, x in zip(w, xs))

    def forward(self, f):
        td = list(f)
        for i in range(self.n - 2, -1, -1):
            td[i] = self.td[i](self.fuse(self.w_td[i], [f[i], resize(td[i + 1], f[i].shape[-2:])]))
        out = [td[0]]
        for i in range(1, self.n):
            down = resize(out[-1], f[i].shape[-2:])
            xs = [f[i], td[i], down] if i < self.n - 1 else [f[i], down]
            out.append(self.bu[i - 1](self.fuse(self.w_bu[i - 1][:len(xs)], xs)))
        return out


class DCNCoord(nn.Module):
    """Modulated deformable conv (DCNv2) followed by Coordinate Attention, with a residual connection."""
    def __init__(self, c):
        super().__init__()
        self.off = nn.Conv2d(c, 27, 3, 1, 1)
        nn.init.zeros_(self.off.weight); nn.init.zeros_(self.off.bias)
        self.dcn = DeformConv2d(c, c, 3, padding=1, bias=False)
        self.norm = gn(c)
        r = max(16, c // 8)
        self.sq = nn.Sequential(nn.Conv2d(c, r, 1), nn.GroupNorm(4, r), nn.SiLU(inplace=True))
        self.h, self.w = nn.Conv2d(r, c, 1), nn.Conv2d(r, c, 1)

    def forward(self, x):
        with torch.autocast(x.device.type, enabled=False):          # offsets need full precision
            xf = x.float()
            o = self.off(xf)
            y = F.silu(self.norm(self.dcn(xf, o[:, :18], 2 * o[:, 18:].sigmoid())))
        H, W = y.shape[-2:]
        z = self.sq(torch.cat([y.mean(3, keepdim=True), y.mean(2, keepdim=True).transpose(2, 3)], 2))
        a, b = z.split([H, W], 2)
        return x + y * self.h(a).sigmoid() * self.w(b.transpose(2, 3)).sigmoid()


class P5Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        lay = nn.TransformerEncoderLayer(c, 4, 4 * c, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(lay, 2, enable_nested_tensor=False)

    def forward(self, x):
        B, C, H, W = x.shape
        q = C // 4
        f = 1.0 / (100 ** (torch.arange(q, device=x.device).float() / q))
        y, z = torch.arange(H, device=x.device).float()[:, None] * f, torch.arange(W, device=x.device).float()[:, None] * f
        pos = torch.cat([torch.cat([y.sin(), y.cos()], 1)[:, None].expand(H, W, 2 * q),
                         torch.cat([z.sin(), z.cos()], 1)[None].expand(H, W, 2 * q)], 2).reshape(1, H * W, C)
        t = self.enc(x.flatten(2).transpose(1, 2) + pos.to(x.dtype))
        return t.transpose(1, 2).reshape(B, C, H, W)


STEP_FLAGS = ["bifpn_p2", "dcn_ca", "p5_attn", "ordinal", "tal"]


def step_config(step):
    k = "ABCDEF".index(step)
    return {f: i < k for i, f in enumerate(STEP_FLAGS)}


MASK_CH, N_DYN = 8, (8 + 2) * 8 + 8 + 8 * 8 + 8 + 8 + 1       # 169 weights per instance


class CanopySegNet(nn.Module):
    def __init__(self, cfg, mean=(.5, .5, .5), std=(.25, .25, .25), pretrained=True, c=128, light_head=False):
        super().__init__()
        self.cfg = dict(cfg)
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255)
        self.backbone = Backbone(pretrained)
        self.first = 0 if cfg["bifpn_p2"] else 1
        self.strides = [4, 8, 16, 32][self.first:]
        n = len(self.strides)
        self.lat = nn.ModuleList(nn.Sequential(nn.Conv2d(k, c, 1, bias=False), gn(c))
                                 for k in self.backbone.channels[self.first:])
        self.attn = P5Attention(c) if cfg["p5_attn"] else nn.Identity()
        self.neck = nn.Sequential(BiFPNLayer(n, c), BiFPNLayer(n, c)) if cfg["bifpn_p2"] else FPN(n, c)
        self.dcn = nn.ModuleList([DCNCoord(c), DCNCoord(c)]) if cfg["dcn_ca"] else None
        block = (lambda: sep_conv(c)) if light_head else (lambda: conv_gn(c, c))
        self.cls_tower = nn.Sequential(*[block() for _ in range(4)])
        self.reg_tower = nn.Sequential(*[block() for _ in range(4)])
        self.n_cls = 4 if cfg["ordinal"] else 6
        self.cls_out = nn.Conv2d(c, self.n_cls, 3, 1, 1)
        if cfg["ordinal"]:                                   # CORAL: one shared logit, two ordered thresholds
            self.stage_out = nn.Conv2d(c, 1, 3, 1, 1, bias=False)
            self.stage_b = nn.Parameter(torch.tensor([0.2, 0.4]))   # stored / 10 so the thresholds can move
        self.box_out, self.q_out = nn.Conv2d(c, 4, 3, 1, 1), nn.Conv2d(c, 1, 3, 1, 1)
        self.ctrl = nn.Conv2d(c, N_DYN, 3, 1, 1)
        self.scales = nn.Parameter(torch.ones(n))
        self.mask_in = nn.ModuleList(conv_gn(c, 64) for _ in range(2 if cfg["bifpn_p2"] else 1))
        self.mask_branch = nn.Sequential(conv_gn(64, 64), conv_gn(64, 64), nn.Conv2d(64, MASK_CH, 1))
        for m in [self.cls_out, self.box_out, self.q_out, self.ctrl]:
            nn.init.normal_(m.weight, std=0.01); nn.init.zeros_(m.bias)
        nn.init.constant_(self.cls_out.bias, -math.log(99))
        nn.init.constant_(self.box_out.bias, 0.7)

    def forward(self, x):
        x = (x.float() - self.mean) / self.std
        f = [l(k) for l, k in zip(self.lat, self.backbone(x)[self.first:])]
        f[-1] = self.attn(f[-1])
        f = list(self.neck(f))
        if self.dcn is not None:
            f[0], f[1] = self.dcn[0](f[0]), self.dcn[1](f[1])
        size = (x.shape[-2] // 4, x.shape[-1] // 4)
        mf = sum(F.interpolate(m(k), size=size, mode="bilinear", align_corners=False) if k.shape[-2:] != size else m(k)
                 for m, k in zip(self.mask_in, f))
        out = defaultdict(list)
        flat = lambda t: t.flatten(2).transpose(1, 2)
        for i, (p, s) in enumerate(zip(f, self.strides)):
            a, b = self.cls_tower(p), self.reg_tower(p)
            out["cls"].append(flat(self.cls_out(a)))
            if self.cfg["ordinal"]:
                out["stage"].append(flat(self.stage_out(a)))
            out["box"].append(flat((self.box_out(b).float() * self.scales[i]).clamp(-6, 6).exp() * s))
            out["q"].append(flat(self.q_out(b)))
            out["ctrl"].append(flat(self.ctrl(b)))
            h, w = p.shape[-2:]
            yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
            out["pts"].append(torch.stack([(xx.flatten() + .5) * s, (yy.flatten() + .5) * s], 1))
            out["stride"].append(torch.full((h * w,), float(s), device=x.device))
        o = {k: torch.cat(v, 0 if k in ("pts", "stride") else 1).float() for k, v in out.items()}
        o["mask_feat"] = self.mask_branch(mf).float()
        d = o.pop("box")
        o["ltrb"] = d
        o["boxes"] = torch.cat([o["pts"] - d[..., :2], o["pts"] + d[..., 2:]], -1)
        if self.cfg["ordinal"]:
            b0, gap = 10 * self.stage_b[0], F.softplus(10 * self.stage_b[1])
            o["stage"] = o["stage"] + torch.stack([b0, b0 - gap])   # P(>=mature) >= P(>=post)
        return o

    def class_probs(self, o):
        p = o["cls"].sigmoid()
        if not self.cfg["ordinal"]:
            return p
        g = o["stage"].sigmoid()
        pod = p[..., 3:4]
        return torch.cat([p[..., :3], pod * (1 - g[..., :1]), pod * (g[..., :1] - g[..., 1:]), pod * g[..., 1:]], -1)


def dynamic_masks(feat, ctrl, pts, stride):
    """feat 8xHxW, ctrl Nx169 -> N mask logits at 1/4 resolution."""
    N, (H, W) = len(ctrl), feat.shape[-2:]
    yy = (torch.arange(H, device=feat.device) + .5) * 4
    xx = (torch.arange(W, device=feat.device) + .5) * 4
    soi = (stride * 8)[:, None, None]
    rx = ((xx[None, None] - pts[:, 0, None, None]) / soi).expand(N, H, W)
    ry = ((yy[None, :, None] - pts[:, 1, None, None]) / soi).expand(N, H, W)
    x = torch.cat([feat[None].expand(N, -1, -1, -1), rx[:, None], ry[:, None]], 1)
    w1, b1, w2, b2, w3, b3 = ctrl.split([80, 8, 64, 8, 8, 1], 1)
    x = x.reshape(1, N * 10, H, W)
    x = F.relu(F.conv2d(x, w1.reshape(N * 8, 10, 1, 1), b1.reshape(-1), groups=N))
    x = F.relu(F.conv2d(x, w2.reshape(N * 8, 8, 1, 1), b2.reshape(-1), groups=N))
    return F.conv2d(x, w3.reshape(N, 8, 1, 1), b3.reshape(-1), groups=N)[0]


# =============================== LOSSES ===============================
def box_iou_pair(a, b, giou=False):
    lt, rb = torch.max(a[..., :2], b[..., :2]), torch.min(a[..., 2:], b[..., 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    ar = lambda t: (t[..., 2] - t[..., 0]).clamp(min=0) * (t[..., 3] - t[..., 1]).clamp(min=0)
    un = ar(a) + ar(b) - inter + 1e-7
    iou = inter / un
    if not giou:
        return iou
    e = (torch.max(a[..., 2:], b[..., 2:]) - torch.min(a[..., :2], b[..., :2])).clamp(min=0)
    c = e[..., 0] * e[..., 1] + 1e-7
    return iou - (c - un) / c


@torch.no_grad()
def assign_fcos(pts, stride, boxes, first_stride):
    """Center sampling + size range per level. Returns gt index per point (-1 = background)."""
    lo = torch.where(stride == first_stride, torch.zeros_like(stride), stride * 16 / 2)
    hi = torch.where(stride == 32, torch.full_like(stride, 1e8), stride * 16)
    d = torch.cat([pts[:, None] - boxes[None, :, :2], boxes[None, :, 2:] - pts[:, None]], -1)
    inside, size = d.min(-1).values > 0, d.max(-1).values
    ctr = (boxes[:, :2] + boxes[:, 2:]) / 2
    near = (pts[:, None] - ctr[None]).abs().max(-1).values < 1.5 * stride[:, None]
    area = ((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]))[None].expand(len(pts), -1)
    ok = inside & near & (size >= lo[:, None]) & (size <= hi[:, None])
    a, gi = torch.where(ok, area, torch.full_like(area, 1e10)).min(1)
    gi = torch.where(a < 1e10, gi, torch.full_like(gi, -1))
    for g in range(len(boxes)):                               # no organ may be left without a point
        if not (gi == g).any():
            half = (boxes[g, 2:] - boxes[g, :2]).max() / 2
            dist = (pts - ctr[g]).abs().sum(1) + 1e5 * ((half < lo) | (half > hi)) + 1e7 * (gi >= 0)
            gi[dist.argmin()] = g
    return gi


@torch.no_grad()
def assign_tal(pts, probs, pboxes, boxes, labels, topk=13):
    """Task-aligned assignment: rank points by class score x IoU^6. Returns gt index and soft target."""
    G, P = len(boxes), len(pts)
    d = torch.cat([pts[None] - boxes[:, None, :2], boxes[:, None, 2:] - pts[None]], -1)
    inside = d.min(-1).values > 0
    ctr = (boxes[:, :2] + boxes[:, 2:]) / 2
    empty = ~inside.any(1)
    if empty.any():
        inside[empty, torch.cdist(ctr[empty], pts).argmin(1)] = True
    iou = box_iou_pair(boxes[:, None], pboxes[None])
    metric = probs[:, labels].T * iou.pow(6) * inside
    metric = metric + 1e-12 * inside * (1 + iou)
    top = metric.topk(min(topk, P), 1).indices
    pos = torch.zeros_like(inside).scatter_(1, top, True) & inside
    best = torch.where(pos, iou + 1e-6, torch.full_like(iou, -1)).max(0)
    gi = torch.where(best.values >= 0, best.indices, torch.full_like(best.indices, -1))
    keep = pos & (gi[None] == torch.arange(G, device=pts.device)[:, None])
    m, u = metric * keep, iou * keep
    t = m / m.max(1, keepdim=True).values.clamp(min=1e-20) * u.max(1, keepdim=True).values
    return gi, t.max(0).values.clamp(0, 1)


class Criterion:
    W = dict(cls=1.0, box=2.0, quality=1.0, mask=2.0, stage=0.5)

    def __init__(self, cfg, max_mask=48):
        self.cfg, self.max_mask = cfg, max_mask

    def __call__(self, model, o, targets):
        dev = o["cls"].device
        organ, stage = torch.tensor(ORGAN, device=dev), torch.tensor(STAGE, device=dev)
        B, P = o["cls"].shape[:2]
        probs = model.class_probs(o).detach()
        soft = torch.zeros_like(o["cls"])
        hit, mask_l, mask_n = [], [], 0
        for b in range(B):
            boxes, labels = targets[b]["boxes"].to(dev), targets[b]["labels"].to(dev)
            if len(boxes) == 0:
                continue
            if self.cfg["tal"]:
                gi, t = assign_tal(o["pts"], probs[b], o["boxes"][b].detach(), boxes, labels)
            else:
                gi = assign_fcos(o["pts"], o["stride"], boxes, model.strides[0])
                t = torch.ones(P, device=dev)
            idx = torch.where(gi >= 0)[0]
            g = gi[idx]
            col = organ[labels[g]] if self.cfg["ordinal"] else labels[g]
            soft[b, idx, col] = t[idx]
            hit.append((torch.full_like(idx, b), idx, boxes[g], labels[g], t[idx]))
            pick = []                                          # equal share of mask samples for every organ
            per = max(1, self.max_mask // len(boxes))
            for k in range(len(boxes)):
                w = torch.where(g == k)[0]
                pick.append(w[torch.randperm(len(w), device=dev)[:per]])
            pick = torch.cat(pick)[: 2 * self.max_mask]
            if len(pick):
                i, gt = idx[pick], targets[b]["masks"].to(dev)[g[pick]].float()
                lg = dynamic_masks(o["mask_feat"][b], o["ctrl"][b, i], o["pts"][i], o["stride"][i])
                p = lg.sigmoid()
                dice = 1 - (2 * (p * gt).sum((1, 2)) + 1) / ((p * p).sum((1, 2)) + (gt * gt).sum((1, 2)) + 1)
                H, W = gt.shape[-2:]
                bx = boxes[g[pick]] / 4
                m = 0.1 * (bx[:, 2:] - bx[:, :2]) + 1            # BCE inside the slightly enlarged box
                yy, xx = torch.arange(H, device=dev)[None, :, None] + .5, torch.arange(W, device=dev)[None, None] + .5
                e = lambda v: v[:, None, None]
                roi = ((xx > e(bx[:, 0] - m[:, 0])) & (xx < e(bx[:, 2] + m[:, 0])) &
                       (yy > e(bx[:, 1] - m[:, 1])) & (yy < e(bx[:, 3] + m[:, 1]))).float()
                bce = (F.binary_cross_entropy_with_logits(lg, gt, reduction="none") * roi).sum((1, 2)) / roi.sum((1, 2)).clamp(min=1)
                mask_l.append((dice + bce).sum()); mask_n += len(pick)
        p = o["cls"].sigmoid()
        bce = F.binary_cross_entropy_with_logits(o["cls"], soft, reduction="none")
        zero = sum(v.sum() for k, v in o.items() if k not in ("pts", "stride")) * 0.0
        L = dict(cls=zero, box=zero, quality=zero, mask=zero, stage=zero)
        n_pos = max(1, sum(len(h[1]) for h in hit))
        if self.cfg["tal"]:                                    # varifocal
            w = torch.where(soft > 0, soft, 0.75 * p.detach().pow(2))
            norm = soft.sum().clamp(min=1)
        else:                                                  # focal
            pt = p * soft + (1 - p) * (1 - soft)
            w = (0.25 * soft + 0.75 * (1 - soft)) * (1 - pt).pow(2)
            norm = n_pos
        L["cls"] = (w * bce).sum() / norm
        if hit:
            bi, pi, gb, gl, t = (torch.cat(z) for z in zip(*hit))
            pb = o["boxes"][bi, pi]
            iou = box_iou_pair(pb.detach(), gb)
            if self.cfg["tal"]:
                qt, bw = iou, t
            else:
                d = torch.cat([o["pts"][pi] - gb[:, :2], gb[:, 2:] - o["pts"][pi]], 1).clamp(min=1e-3)
                l, u, r, dn = d.unbind(1)
                qt = (torch.min(l, r) / torch.max(l, r) * torch.min(u, dn) / torch.max(u, dn)).sqrt()
                bw = qt.clamp(min=0.05)
            L["box"] = ((1 - box_iou_pair(pb, gb, giou=True)) * bw).sum() / bw.sum().clamp(min=1 if self.cfg["tal"] else 1e-3)
            L["quality"] = F.binary_cross_entropy_with_logits(o["q"][bi, pi, 0], qt)
            L["mask"] = sum(mask_l) / max(1, mask_n)
            pods = stage[gl] >= 0
            if self.cfg["ordinal"] and pods.any():
                s = stage[gl][pods]
                L["stage"] = F.binary_cross_entropy_with_logits(
                    o["stage"][bi, pi][pods], torch.stack([s >= 1, s >= 2], 1).float())
        return sum(self.W[k] * v for k, v in L.items()) + zero, {k: float(v.detach()) for k, v in L.items()}


# =============================== INFERENCE + EVALUATION ===============================
def amp(dev):
    return torch.autocast("cuda", dtype=torch.float16) if dev.type == "cuda" else contextlib.nullcontext()


def letterbox(img, size):
    W, H = size
    s = min(W / img.shape[1], H / img.shape[0])
    w, h = round(img.shape[1] * s), round(img.shape[0] * s)
    out = np.full((H, W, 3), 114, np.uint8)
    out[:h, :w] = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out, w / img.shape[1], h / img.shape[0]


@torch.no_grad()
def detect(model, x, thr=0.001, iou=0.6, top=100):
    """x: 1x3xHxW uint8 tensor. Boxes in network pixels, mask logits at 1/4 resolution."""
    with amp(x.device):
        o = model(x)
    s = (model.class_probs(o)[0] * o["q"][0].sigmoid()).sqrt()
    pi, ci = torch.where(s > thr)
    sc = s[pi, ci]
    if len(sc) > 3000:
        sc, k = sc.topk(3000); pi, ci = pi[k], ci[k]
    b = o["boxes"][0][pi]
    H, W = x.shape[-2:]
    b = torch.stack([b[:, 0].clamp(0, W), b[:, 1].clamp(0, H), b[:, 2].clamp(0, W), b[:, 3].clamp(0, H)], 1)
    ok = ((b[:, 2:] - b[:, :2]) > 1).all(1)
    pi, ci, sc, b = pi[ok], ci[ok], sc[ok], b[ok]
    k = batched_nms(b, sc, ci, iou)[:top]
    pi, ci, sc, b = pi[k], ci[k], sc[k], b[k]
    m = dynamic_masks(o["mask_feat"][0], o["ctrl"][0, pi], o["pts"][pi], o["stride"][pi]) if len(k) else b.new_zeros((0, H // 4, W // 4))
    return b, sc, ci, m


@torch.no_grad()
def predict(model, recs, size=(1280, 960), full_res=False):
    """COCO-style predictions + ground truth. full_res=True works at the original image resolution."""
    from pycocotools import mask as MU
    model.eval()
    dev = next(model.parameters()).device
    preds, gts, images = [], [], []
    for i, e in enumerate(recs):
        im, kx, ky = letterbox(e["img"], size)
        b, sc, ci, m = detect(model, torch.from_numpy(im).permute(2, 0, 1)[None].to(dev))
        W, H = (e["w"], e["h"]) if full_res else (int(e["img"].shape[1] * kx), int(e["img"].shape[0] * ky))
        fx, fy = e["img"].shape[1] * kx / W, e["img"].shape[0] * ky / H          # output px -> network px
        images.append(dict(id=i, file_name=e["name"], width=W, height=H))
        b, sc, ci, m = b.cpu().numpy(), sc.cpu().numpy(), ci.cpu().numpy(), m.float().cpu().numpy()
        for bb, s, c, lg in zip(b, sc, ci, m):
            x0, y0 = max(0, int(bb[0] / fx)), max(0, int(bb[1] / fy))
            x1, y1 = min(W, math.ceil(bb[2] / fx)), min(H, math.ceil(bb[3] / fy))
            if x1 <= x0 or y1 <= y0:
                continue
            M = np.array([[fx / 4, 0, (x0 + .5) * fx / 4 - .5], [0, fy / 4, (y0 + .5) * fy / 4 - .5]], np.float32)
            crop = cv2.warpAffine(lg, M, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                  borderMode=cv2.BORDER_REPLICATE) > 0
            full = np.zeros((H, W), np.uint8, order="F")
            full[y0:y1, x0:x1] = crop
            r = MU.encode(full); r["counts"] = r["counts"].decode()
            preds.append(dict(image_id=i, category_id=int(c) + 1, score=float(s), segmentation=r,
                              bbox=[float(bb[0] / fx), float(bb[1] / fy), float((bb[2] - bb[0]) / fx), float((bb[3] - bb[1]) / fy)]))
        k = np.array([W / e["w"], H / e["h"]], np.float32)
        for c, p in e["polys"]:
            q = p * k
            r = MU.merge(MU.frPyObjects([q.flatten().astype(float).tolist()], H, W)); r["counts"] = r["counts"].decode()
            x, y = q.min(0); X, Y = q.max(0)
            gts.append(dict(id=len(gts) + 1, image_id=i, category_id=c + 1, iscrowd=0, area=float(MU.area(r)),
                            segmentation=r, bbox=[float(x), float(y), float(X - x), float(Y - y)]))
    gt = dict(images=images, annotations=gts, categories=[dict(id=i + 1, name=n) for i, n in enumerate(CLASSES)])
    return preds, gt


def coco_ap(preds, gt, kind):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    if not preds or not gt["annotations"]:
        return dict(map50=0.0, map=0.0, ap50={}, ap={})
    with contextlib.redirect_stdout(open(os.devnull, "w")):
        G = COCO(); G.dataset = copy.deepcopy(gt); G.createIndex()
        ps = copy.deepcopy(preds)
        if kind == "bbox":                     # otherwise pycocotools derives area from the mask
            for p in ps:
                p.pop("segmentation")
        E = COCOeval(G, G.loadRes(ps), kind)
        E.evaluate(); E.accumulate()
    pr = E.eval["precision"][:, :, :, 0, -1]                   # IoU x recall x class
    mean = lambda a: float(a[a > -1].mean()) if (a > -1).any() else float("nan")
    a50 = {CLASSES[c]: mean(pr[0, :, c]) for c in range(6)}
    a = {CLASSES[c]: mean(pr[:, :, c]) for c in range(6)}
    return dict(map50=float(np.nanmean(list(a50.values()))), map=float(np.nanmean(list(a.values()))), ap50=a50, ap=a)


def match(preds, gt, conf, kind="segm", iou_thr=0.5):
    """Greedy matching at one confidence. Overlapping predictions of different classes are merged first."""
    from pycocotools import mask as MU
    cm = np.zeros((7, 7), int)                 # rows = truth (+background), cols = prediction (+missed)
    ious, count_err = [], []
    P, G = defaultdict(list), defaultdict(list)
    for p in preds:
        if p["score"] >= conf:
            P[p["image_id"]].append(p)
    for g in gt["annotations"]:
        G[g["image_id"]].append(g)
    key = "segmentation" if kind == "segm" else "bbox"
    for im in gt["images"]:
        ps, gs = P[im["id"]], G[im["id"]]
        if ps:
            b = torch.tensor([p["bbox"] for p in ps]); b[:, 2:] += b[:, :2]
            ps = [ps[k] for k in nms(b, torch.tensor([p["score"] for p in ps]), 0.6).tolist()]
        count_err.append(abs(len(ps) - len(gs)))
        used = set()
        M = np.asarray(MU.iou([p[key] for p in ps], [g[key] for g in gs], [0] * len(gs))) if ps and gs else None
        for i, p in enumerate(ps):
            j = -1
            if M is not None:
                # same-class partner first, then any class (that is a class confusion)
                c = sorted((g for g in range(len(gs)) if g not in used and M[i, g] >= iou_thr),
                           key=lambda g: (gs[g]["category_id"] == p["category_id"], M[i, g]), reverse=True)
                j = c[0] if c else -1
            if j < 0:
                cm[6, p["category_id"] - 1] += 1
                continue
            used.add(j)
            cm[gs[j]["category_id"] - 1, p["category_id"] - 1] += 1
            if gs[j]["category_id"] == p["category_id"]:
                ious.append(M[i, j])
        for j, g in enumerate(gs):
            if j not in used:
                cm[g["category_id"] - 1, 6] += 1
    tp = np.trace(cm[:6, :6])
    pr, rc = tp / max(1, cm[:, :6].sum()), tp / max(1, cm[:6].sum())
    v = np.array(ious) if ious else np.zeros(1)
    return dict(precision=float(pr), recall=float(rc), f1=float(2 * pr * rc / max(1e-9, pr + rc)),
                dice=float((2 * v / (1 + v)).mean()), iou=float(v.mean()), count_mae=float(np.mean(count_err or [0])),
                class_recall={CLASSES[c]: float(cm[c, c] / cm[c].sum()) if cm[c].sum() else float("nan") for c in range(6)}, cm=cm)


def best_conf(preds, gt):
    return max(np.arange(0.1, 0.75, 0.05), key=lambda t: match(preds, gt, t)["f1"])


# =============================== TRAINING ===============================
class EMA:
    def __init__(self, model, decay=0.9998):
        self.m, self.d, self.n = copy.deepcopy(model).eval(), decay, 0
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        d = self.d * (1 - math.exp(-self.n / 2000))            # ramp-up, as in YOLO
        for a, b in zip(self.m.state_dict().values(), model.state_dict().values()):
            if a.dtype.is_floating_point:
                a.mul_(d).add_(b.detach(), alpha=1 - d)
            else:
                a.copy_(b)


def save_atomic(obj, path):
    torch.save(obj, path + ".tmp"); os.replace(path + ".tmp", path)


def train(data, out, step="A", seed=42, epochs=100, base=1280, batch=2, accum=2, lr=2e-4, warmup=500, patience=20,
          workers=2, pretrained=True, light_head=False, val_every=1, multiscale=True, overrides=None, stop_at=None):
    """stop_at: clock time (time.time()) after which no new epoch starts. Trains one run. Safe to call again after a disconnect: it continues from last.pt."""
    os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(seed)
    cfg = {**step_config(step), **(overrides or {})}
    mean, std = channel_stats(data["train"])
    meta = dict(cfg=cfg, mean=mean, std=std, light_head=light_head, step=step, seed=seed, base=base)
    last = os.path.join(out, "last.pt")
    ck = torch.load(last, map_location="cpu", weights_only=False) if os.path.exists(last) else None
    if ck and ck["meta"]["cfg"] != cfg or ck and ck["meta"]["light_head"] != light_head:
        raise ValueError(f"{out} holds a run with other settings. Use another run name.")
    model = CanopySegNet(cfg, mean, std, pretrained and ck is None, light_head=light_head).to(dev)
    ds = TrainSet(data["train"])
    loader = DataLoader(ds, batch_sampler=MultiScaleBatches(len(ds), batch, base, multiscale), num_workers=workers,
                        collate_fn=collate, worker_init_fn=worker_seed, pin_memory=dev.type == "cuda")
    ups = max(1, len(loader) // accum)
    total, warmup = ups * epochs, min(warmup, ups * epochs // 5)
    bb = [p for p in model.backbone.parameters()]
    ids = {id(p) for p in bb}
    rest = [p for p in model.parameters() if id(p) not in ids]
    groups = []
    for ps, k in ((bb, 0.1), (rest, 1.0)):                     # no weight decay on norms and biases
        groups += [dict(params=[p for p in ps if p.ndim > 1], lr=lr * k, weight_decay=0.05),
                   dict(params=[p for p in ps if p.ndim <= 1], lr=lr * k, weight_decay=0.0)]
    opt = torch.optim.AdamW(groups)
    f = lambda i: (i + 1) / warmup if i < warmup else 0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * (i - warmup) / max(1, total - warmup)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, f)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ema, crit = EMA(model), Criterion(cfg)
    start, best, best_ep, hist, longest = 0, -1.0, 0, [], 0.0
    if ck:
        model.load_state_dict(ck["model"]); ema.m.load_state_dict(ck["ema"]); ema.n = ck["ema_n"]
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"]); scaler.load_state_dict(ck["scaler"])
        start, best, best_ep, hist = ck["epoch"], ck["best"], ck["best_ep"], ck["hist"]
        seed_all(seed + start)
        print(f"Resuming from epoch {start} (best mask mAP@50 so far {best:.3f})")
    print(f"Step {step} seed {seed} on {dev}: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters, {ups} updates/epoch")
    for ep in range(start, epochs):
        if hist and ep - max(best_ep, warmup // ups) >= patience:      # never stop during warmup
            print(f"Early stop: no improvement for {patience} epochs."); break
        t0 = time.time()
        if stop_at and t0 + 1.3 * longest > stop_at:
            print(f"Time limit reached after epoch {ep}. Run again to continue."); return None
        model.train()
        if ep >= epochs - 10:
            ds.mosaic = 0.0
        agg, seen = Counter(), 0
        opt.zero_grad(set_to_none=True)
        for i, (x, t) in enumerate(loader):
            if i >= ups * accum:
                break
            with amp(dev):
                o = model(x.to(dev, non_blocking=True))
            loss, parts = crit(model, o, t)
            if not torch.isfinite(loss):
                print("  non-finite loss, batch skipped"); continue
            scaler.scale(loss / accum).backward()
            agg.update(parts); agg["loss"] += float(loss.detach()); seen += 1
            if (i + 1) % accum == 0:
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step(); ema.update(model)
        row = dict(epoch=ep + 1, **{f"train_{k}": v / max(1, seen) for k, v in agg.items()})
        if (ep + 1) % val_every == 0 or ep + 1 == epochs:
            row["val_loss"] = val_loss(ema.m, data["val"], crit, (base, base * 3 // 4))
            pr, gt = predict(ema.m, data["val"], (base, base * 3 // 4))
            sm, bx = coco_ap(pr, gt, "segm"), coco_ap(pr, gt, "bbox")
            row.update(mask_map50=sm["map50"], mask_map=sm["map"], box_map50=bx["map50"], box_map=bx["map"],
                       bud_ap50=sm["ap50"].get("bud", float("nan")))
            if sm["map50"] > best:
                best, best_ep = sm["map50"], ep + 1
                save_atomic(dict(model=ema.m.state_dict(), meta=meta, epoch=ep + 1, map50=best), os.path.join(out, "best.pt"))
        row["seconds"] = time.time() - t0
        hist.append(row)
        save_atomic(dict(model=model.state_dict(), ema=ema.m.state_dict(), ema_n=ema.n, opt=opt.state_dict(), sched=sched.state_dict(),
                         scaler=scaler.state_dict(), epoch=ep + 1, best=best, best_ep=best_ep, hist=hist, meta=meta), last)
        json.dump(hist, open(os.path.join(out, "history.json"), "w"), indent=1)
        print(f"[{ep + 1:3d}/{epochs}] loss {row.get('train_loss', float('nan')):.3f} val {row.get('val_loss', float('nan')):.3f} | "
              f"mask mAP50 {row.get('mask_map50', float('nan')):.3f} box mAP50 {row.get('box_map50', float('nan')):.3f} "
              f"bud AP50 {row.get('bud_ap50', float('nan')):.3f} | best {best:.3f} @ {best_ep} | {time.time() - t0:.0f}s", flush=True)
        longest = max(longest, time.time() - t0)
    return os.path.join(out, "best.pt")


@torch.no_grad()
def val_loss(model, recs, crit, size):
    dev, tot = next(model.parameters()).device, []
    model.eval()
    W, H = size
    for e in recs:
        im, kx, ky = letterbox(e["img"], size)
        boxes, labels, masks = [], [], []
        for c, p in e["cpolys"]:
            q = p * np.array([kx, ky], np.float32)
            m = np.zeros((H // 4, W // 4), np.uint8)
            cv2.fillPoly(m, [np.round(q / 4).astype(np.int32)], 1)
            boxes.append([*q.min(0), *q.max(0)]); labels.append(c); masks.append(m > 0)
        t = dict(boxes=torch.tensor(np.array(boxes, np.float32)).reshape(-1, 4), labels=torch.tensor(labels, dtype=torch.long),
                 masks=torch.from_numpy(np.stack(masks)) if masks else torch.zeros((0, H // 4, W // 4), dtype=torch.bool))
        x = torch.from_numpy(im).permute(2, 0, 1)[None].to(dev)
        with amp(dev):
            o = model(x)
        tot.append(float(crit(model, o, [t])[0]))
    return float(np.mean(tot)) if tot else float("nan")


def load_model(path, dev=None):
    dev = dev or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = ck["meta"]
    model = CanopySegNet(m["cfg"], m["mean"], m["std"], False, light_head=m["light_head"])
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), m


def gflops(model, size=(1280, 960)):
    """GFLOPs = 2 x multiply-adds, the convention YOLO tables use. Includes the deformable convs."""
    from torch.utils.flop_counter import FlopCounterMode
    dev, extra, hooks = next(model.parameters()).device, [0], []
    for m in model.modules():
        if isinstance(m, DeformConv2d):
            hooks.append(m.register_forward_hook(lambda m, i, o: extra.__setitem__(0, extra[0] + 2 * o[0].numel() * m.in_channels * 9)))
    x = torch.zeros(1, 3, size[1], size[0], dtype=torch.uint8, device=dev)
    with torch.no_grad(), FlopCounterMode(display=False) as f:
        model.eval()(x)
    for h in hooks:
        h.remove()
    return (f.get_total_flops() + extra[0]) / 1e9


def evaluate(path, data, out, full_res=True):
    """Confidence is chosen on val, then everything is reported on test at the original resolution."""
    model, meta = load_model(path)
    size = (meta["base"], meta["base"] * 3 // 4)
    dev = next(model.parameters()).device
    conf = float(best_conf(*predict(model, data["val"], size)))
    preds, gt = predict(model, data["test"], size, full_res)
    sm, bx = coco_ap(preds, gt, "segm"), coco_ap(preds, gt, "bbox")
    a, b = match(preds, gt, conf, "segm"), match(preds, gt, conf, "bbox")
    x = torch.zeros(1, 3, size[1], size[0], dtype=torch.uint8, device=dev)
    sync = torch.cuda.synchronize if dev.type == "cuda" else (lambda: None)
    n = 30 if dev.type == "cuda" else 2
    for _ in range(n // 3 + 1):
        detect(model, x)
    sync(); t = time.time()
    for _ in range(n):
        detect(model, x)
    sync()
    r = dict(run=f"{meta['step']}_seed{meta['seed']}", conf=conf,
             box_precision=b["precision"], box_recall=b["recall"], box_mAP50=bx["map50"], box_mAP50_95=bx["map"],
             mask_precision=a["precision"], mask_recall=a["recall"], mask_mAP50=sm["map50"], mask_mAP50_95=sm["map"],
             mask_F1=a["f1"], dice=a["dice"], mask_IoU=a["iou"], count_MAE=a["count_mae"],
             params_M=sum(p.numel() for p in model.parameters()) / 1e6, GFLOPs=gflops(model, size), FPS=n / (time.time() - t),
             recall_per_class=a["class_recall"], mask_AP50_per_class=sm["ap50"])
    json.dump(preds, open(os.path.join(out, "predictions_test_coco.json"), "w"))
    json.dump(gt, open(os.path.join(out, "groundtruth_test_coco.json"), "w"))
    json.dump(r, open(os.path.join(out, "metrics_test.json"), "w"), indent=1)
    np.savetxt(os.path.join(out, "confusion_matrix.csv"), a["cm"], fmt="%d", delimiter=",")
    print(f"\nTEST RESULTS  {r['run']}  (confidence {conf:.2f}, chosen on val)")
    for k, v in r.items():
        if isinstance(v, float) and k != "conf":
            print(f"  {k:16s}{v:9.3f}")
    print("\nConfusion matrix, mask IoU >= 0.5 (rows = truth, columns = prediction)")
    short = ["leaf", "flower", "bud", "pre", "mature", "post"]
    print(f"{'':12s}" + "".join(f"{s:>8s}" for s in short + ["MISSED"]))
    for n_, row in zip(short + ["background"], a["cm"]):
        print(f"{n_:12s}" + "".join(f"{v:8d}" for v in row))
    return r


def draw(model, e, size, conf):
    im, _, _ = letterbox(e["img"], size)
    dev = next(model.parameters()).device
    b, s, c, m = detect(model, torch.from_numpy(im).permute(2, 0, 1)[None].to(dev), thr=conf)
    k = nms(b, s, 0.6)
    vis = im.copy()
    col = [(60, 200, 60), (255, 120, 200), (255, 220, 0), (0, 180, 255), (255, 120, 0), (200, 40, 40)]
    for i in k.tolist():
        x0, y0, x1, y1 = [int(v) for v in b[i]]
        up = cv2.resize(m[i].float().cpu().numpy(), size, interpolation=cv2.INTER_LINEAR) > 0
        box = np.zeros_like(up); box[y0:y1 + 1, x0:x1 + 1] = True
        up &= box
        vis[up] = (0.5 * vis[up] + 0.5 * np.array(col[int(c[i])])).astype(np.uint8)
        cv2.rectangle(vis, (x0, y0), (x1, y1), col[int(c[i])], 2)
        cv2.putText(vis, f"{CLASSES[int(c[i])]} {float(s[i]):.2f}", (x0 + 2, max(14, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, .55, (255, 255, 255), 2)
    return vis


# =============================== PARALLEL RUNS ===============================
def parse_job(job, default_seed=42):
    """'F' -> ('F', default seed); 'F@7' -> ('F', 7)"""
    step, _, seed = job.partition("@")
    if step not in tuple("ABCDEF"):
        raise ValueError(f"Unknown step {job!r}. Use A-F, or for example F@7 for another seed.")
    return step, int(seed or default_seed)


def job_name(job, light_head, default_seed=42):
    s, k = parse_job(job, default_seed)
    return f"{s}{'_light' if light_head else ''}_seed{k}"


def epochs_done(run):
    try:
        return len(json.load(open(os.path.join(run, "history.json"))))
    except Exception:
        return -1


def sync_runs(src, dst):
    """Copy runs that are further along in src than in dst (used to save to / restore from another place)."""
    os.makedirs(dst, exist_ok=True)
    f = os.path.join(src, "split.json")
    if os.path.exists(f) and not os.path.exists(os.path.join(dst, "split.json")):
        shutil.copyfile(f, os.path.join(dst, "split.json"))
    for run in glob.glob(os.path.join(src, "*", "")):
        to = os.path.join(dst, os.path.basename(run.rstrip("/")))
        if epochs_done(run) > epochs_done(to):
            os.makedirs(to, exist_ok=True)
            names = [n for n in os.listdir(run) if not n.endswith(".tmp")]
            for n in sorted(names, key=lambda n: n == "history.json"):      # history last: it marks a complete copy
                shutil.copyfile(os.path.join(run, n), os.path.join(to, n))


def slots_for(jobs):
    """How many runs fit at once. One run peaked at 13.3 GB on a T4: 1 on T4/L4, 2 on a 40 GB A100, 3 on 80 GB."""
    out = []
    for g in range(torch.cuda.device_count()):
        gb = torch.cuda.get_device_properties(g).total_memory / 1e9
        out += [(k, str(g)) for k in range(min(3, max(1, int(gb // 18))))]
    return [g for _, g in sorted(out)][:len(jobs)]


def run_jobs(jobs, build_args, work, train_args, seed=42, slots=None, save_to=None, save_every=1800):
    """Train every job, several at a time, each in its own process. Finished jobs return at once, unfinished ones resume."""
    slots, queue, live, failed = list(slots or slots_for(jobs)), list(jobs), [], []
    retry, last_save = Counter(), time.time()
    print(f"{len(jobs)} runs, {len(slots)} at a time", flush=True)
    try:
        while queue or live:
            while queue and slots:
                job, gpu = queue.pop(0), slots.pop(0)
                step, sd = parse_job(job, seed)
                run = os.path.join(work, job_name(job, train_args.get("light_head", False), seed))
                os.makedirs(run, exist_ok=True)
                ta = dict(train_args)
                if retry[job]:                                  # out of memory last time: same effective batch, less memory
                    ta["accum"], ta["batch"] = ta["batch"] * ta["accum"], 1
                spec = dict(build=build_args, out=run, train=dict(ta, step=step, seed=sd))
                log = os.path.join(run, "log.txt")
                fh = open(log, "a")
                start = os.path.getsize(log)
                p = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), json.dumps(spec)], stdout=fh,
                                     stderr=subprocess.STDOUT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})
                fh.close()
                live.append(dict(job=job, gpu=gpu, p=p, log=log, pos=start, start=start))
                print(f"{job}: started on GPU {gpu}", flush=True)
            time.sleep(3)
            for r in list(live):
                code = r["p"].poll()
                with open(r["log"]) as fh:
                    fh.seek(r["pos"]); text = fh.read()
                cut = len(text) if code is not None else text.rfind("\n") + 1
                r["pos"] += len(text[:cut].encode())
                for line in text[:cut].splitlines():
                    if line.startswith(("[", "Resuming", "Early stop", "Time limit", "Peak")):
                        print(f"{r['job']:5s}{line}", flush=True)
                if code is None:
                    continue
                live.remove(r); slots.append(r["gpu"])
                if code:
                    with open(r["log"]) as fh:
                        fh.seek(r["start"]); tail = fh.read()
                    if "out of memory" in tail.lower() and not retry[r["job"]]:
                        print(f"{r['job']}: out of GPU memory, continuing with batch 1", flush=True)
                        retry[r["job"]] += 1; queue.insert(0, r["job"])
                    else:
                        failed.append(r["job"]); print(f"{r['job']}: FAILED\n{tail[-1500:]}", flush=True)
                else:
                    print(f"{r['job']}: process finished", flush=True)
                if save_to:
                    sync_runs(work, save_to)
            if save_to and time.time() - last_save > save_every:
                sync_runs(work, save_to); last_save = time.time()
    finally:
        for r in live:
            r["p"].terminate()
        for r in live:
            r["p"].wait()
        if save_to:
            sync_runs(work, save_to)
    return failed


def results_table(work):
    rows = []
    print(f"{'run':20s}{'epochs':>8s}{'mask mAP50':>12s}{'mask mAP':>10s}{'box mAP50':>11s}{'bud AP50':>10s}")
    for f in sorted(glob.glob(os.path.join(work, "*", "history.json"))):
        h = [r for r in json.load(open(f)) if "mask_map50" in r]
        if h:
            b = max(h, key=lambda r: r["mask_map50"])
            print(f"{os.path.basename(os.path.dirname(f)):20s}{h[-1]['epoch']:8d}{b['mask_map50']:12.3f}{b['mask_map']:10.3f}"
                  f"{b['box_map50']:11.3f}{b['bud_ap50']:10.3f}")
            rows.append([os.path.basename(os.path.dirname(f)), h[-1]["epoch"]] +
                        [round(b[k], 4) for k in ("mask_map50", "mask_map", "box_map50", "box_map", "bud_ap50")])
    with open(os.path.join(work, "comparison_validation.csv"), "w") as fh:
        fh.write("run,epochs,mask_mAP50,mask_mAP50_95,box_mAP50,box_mAP50_95,bud_AP50\n")
        fh.writelines(",".join(map(str, r)) + "\n" for r in rows)


if __name__ == "__main__":
    spec = json.loads(sys.argv[1])
    train(build_data(**spec["build"]), spec["out"], **spec["train"])
    if torch.cuda.is_available():
        print(f"Peak GPU memory {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
