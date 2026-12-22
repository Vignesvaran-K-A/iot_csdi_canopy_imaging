import os
import re
import glob
import json
import math
import time
import random
import argparse
from collections import Counter, defaultdict

import numpy as np
import torch
import torchvision.transforms.functional as F
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset import CanopyDataset, LABEL_MAP
from augmentations import CanopyPhotometricAndFlip, CopyPasteTrainDataset
from model import (
    get_instance_segmentation_model,
    get_attention_deformable_maskrcnn,
    activate_focal_fastrcnn_loss,
    configure_input_size,
)


class ToTensor:
    def __call__(self, image, target):
        return F.to_tensor(image), target


def collate_fn(batch):
    return tuple(zip(*batch))


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_project_root():
    """Detects project root from repo checkout, code/, or local D:\\canopy_project workspace."""
    for candidate in (".", "..", r"D:\canopy_project"):
        if os.path.exists(os.path.join(candidate, "dataset_processed")):
            return os.path.abspath(candidate)
    return os.path.abspath(".")


def _extract_day_key(path_str):
    m = re.search(r"day[_\s-]*(\d+(?:\.\d+)?)", os.path.basename(path_str).lower())
    if not m:
        m = re.search(r"day[_\s-]*(\d+(?:\.\d+)?)", path_str.lower())
    if not m:
        return None
    val = m.group(1)
    if "." in val:
        w, f = val.split(".", 1)
        return f"day_{int(w):02d}.{f}"
    return f"day_{int(val):02d}"


def discover_canonical_xml_files(root_dir):
    """
    Discovers all unique day annotation XMLs across root and dataset_day_* folders,
    deduplicating by canonical day tag (root XML takes priority over archive duplicates).
    """
    root_xmls = sorted(glob.glob(os.path.join(root_dir, "*.xml")))
    nested_xmls = sorted(glob.glob(os.path.join(root_dir, "dataset_day_*", "**", "*.xml"), recursive=True))

    by_day = {}
    for p in root_xmls + nested_xmls:
        day_key = _extract_day_key(p)
        if day_key and day_key not in by_day:
            by_day[day_key] = os.path.abspath(p)
    return [by_day[k] for k in sorted(by_day.keys())]


def build_three_way_split(
    dataset,
    split_mode="stratified",
    train_ratio=0.70,
    val_ratio=0.15,
    val_days=("day_08",),
    test_days=("day_09",),
    seed=42,
):
    """
    Partitions dataset into strictly disjoint Train, Val (checkpointing/calibration), and Locked Test indices.
    'stratified' groups by (rarest_present_class, day_tag) so all 6 classes & all days appear in all 3 splits.
    """
    total = len(dataset)
    if split_mode == "cross_day":
        val_set_days = set(val_days)
        test_set_days = set(test_days)
        train_idx, val_idx, test_idx = [], [], []
        for i in range(total):
            day_tag = dataset.get_image_meta(i)["day_tag"]
            if day_tag in test_set_days:
                test_idx.append(i)
            elif day_tag in val_set_days:
                val_idx.append(i)
            else:
                train_idx.append(i)
        return train_idx, val_idx, test_idx

    if split_mode == "random":
        rng = np.random.default_rng(seed)
        perm = rng.permutation(total).tolist()
        n_train = int(train_ratio * total)
        n_val = int(val_ratio * total)
        return perm[:n_train], perm[n_train:n_train + n_val], perm[n_train + n_val:]

    # Multi-label stratified split across (rarest_class, day_tag)
    rarity_order = [6, 2, 5, 4, 3, 1]
    strata = defaultdict(list)
    for i in range(total):
        meta = dataset.get_image_meta(i)
        img_node = dataset.images[i]
        present = set()
        for poly in img_node.findall("polygon"):
            lbl = poly.attrib.get("label", "").strip().lower()
            if lbl in LABEL_MAP:
                present.add(LABEL_MAP[lbl])
        rarest = next((c for c in rarity_order if c in present), 0)
        strata[(rarest, meta["day_tag"])].append(i)

    rng = random.Random(seed)
    train_idx, val_idx, test_idx = [], [], []
    # Distribute strata round-robin weighted 70/15/15 after deterministic shuffle
    for key in sorted(strata.keys()):
        bucket = strata[key][:]
        rng.shuffle(bucket)
        for j, idx in enumerate(bucket):
            phase = (j * 20 + hash(key) % 20) % 20  # 0..19 -> 14 train (70%), 3 val (15%), 3 test (15%)
            # Deterministic fractional assignment keeping rare buckets balanced
            mod = j % 7
            if len(bucket) >= 3:
                n_t = max(1, int(round(train_ratio * len(bucket))))
                n_v = max(1, int(round(val_ratio * len(bucket))))
                if n_t + n_v >= len(bucket):
                    n_t = max(1, len(bucket) - 2)
                    n_v = 1
                if j < n_t:
                    train_idx.append(idx)
                elif j < n_t + n_v:
                    val_idx.append(idx)
                else:
                    test_idx.append(idx)
            else:
                # Tiny stratum (1-2 images): spread across Train/Val/Test cleanly using cumulative deficit
                cur_total = max(1, len(train_idx) + len(val_idx) + len(test_idx))
                val_deficit = val_ratio - (len(val_idx) / cur_total)
                test_deficit = (1.0 - train_ratio - val_ratio) - (len(test_idx) / cur_total)
                if test_deficit > val_deficit and test_deficit > 0.01:
                    test_idx.append(idx)
                elif val_deficit > 0.01:
                    val_idx.append(idx)
                else:
                    train_idx.append(idx)

    return sorted(train_idx), sorted(val_idx), sorted(test_idx)


def compute_split_class_stats(dataset, indices):
    counts = Counter()
    for i in indices:
        for poly in dataset.images[i].findall("polygon"):
            lbl = poly.attrib.get("label", "").strip().lower()
            if lbl in LABEL_MAP:
                counts[LABEL_MAP[lbl]] += 1
    return counts


def compute_class_balanced_weights(train_counts, num_classes=7):
    """Computes damped inverse-frequency focal weights strictly from Train counts."""
    counts = [max(train_counts.get(c, 1), 1) for c in range(1, num_classes)]
    median_c = float(np.median(counts))
    weights = [1.0]  # background
    for c in range(1, num_classes):
        raw = (median_c / max(train_counts.get(c, 1), 1)) ** 0.35
        weights.append(float(np.clip(raw, 0.75, 2.75)))
    return torch.tensor(weights, dtype=torch.float32)


def evaluate_validation_map(model, dataset, val_indices, device, iou_thresh=0.50):
    """Computes Validation Mask mAP@0.50 and Box mAP@0.50 strictly on val_indices."""
    from test_model import run_inference_cache, compute_coco_ap, sweep_optimal_thresholds

    model.eval()
    # Per-epoch validation: top-100 detections and half-resolution masks keep RAM under ~2 GB
    # (full-resolution masks for 55 images could exceed Colab's 12.7 GB and kill the run).
    records = run_inference_cache(model, dataset, val_indices, device, target_size=dataset.target_size,
                                  max_dets=100, mask_stride=2)
    box_ap = compute_coco_ap(records, use_mask=False, iou_thresholds=(iou_thresh,))
    mask_ap = compute_coco_ap(records, use_mask=True, iou_thresholds=(iou_thresh,))
    _, _, best_thresh = sweep_optimal_thresholds(records, iou_thresh=iou_thresh)
    return (
        box_ap["map_per_thresh"][iou_thresh],
        mask_ap["map_per_thresh"][iou_thresh],
        {c: best_thresh[c]["threshold"] for c in range(1, 7)},
    )


def save_split_manifest(dataset, xml_files, train_idx, val_idx, test_idx, out_path, args):
    manifest = {
        "arch": args.arch,
        "split_mode": args.split_mode,
        "seed": args.seed,
        "xml_files": xml_files,
        "counts": {
            "total": len(dataset),
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "split_json": getattr(args, "split_json", None),
        "img_dir": os.path.abspath(args.img_dir) if getattr(args, "img_dir", None) else None,
        "target_size": list(getattr(args, "target_size", (1024, 768))),
        "train_indices": train_idx,
        "val_indices": val_idx,
        "test_indices": test_idx,
        "train_files": [dataset.get_image_meta(i)["raw_name"] for i in train_idx],
        "val_files": [dataset.get_image_meta(i)["raw_name"] for i in val_idx],
        "test_files": [dataset.get_image_meta(i)["raw_name"] for i in test_idx],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def plot_training_history(history, out_path):
    epochs = [h["epoch"] for h in history]
    train_loss = [h["train_loss"] for h in history]
    val_loss = [h["val_loss"] for h in history]
    val_pts = [(h["epoch"], h["val_mask_map50"] * 100, h["val_box_map50"] * 100) for h in history if h["val_mask_map50"] is not None]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    axes[0].plot(epochs, train_loss, marker="o", label="Train Loss")
    axes[0].plot(epochs, val_loss, marker="s", label="Val Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Model 2 Training vs. Validation Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    if val_pts:
        ve, vm, vb = zip(*val_pts)
        axes[1].plot(ve, vm, marker="o", linewidth=2, label="Val Mask mAP@0.50 (%)")
        axes[1].plot(ve, vb, marker="^", linewidth=2, label="Val Box mAP@0.50 (%)")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("mAP@0.50 (%)")
    axes[1].set_title("Validation mAP Progression (Checkpoint Selection)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Train Canopy Model 2 (Attention-Deformable Mask R-CNN) with strict Val/Test separation.")
    parser.add_argument("--data-root", type=str, default=None, help="Dataset root directory.")
    parser.add_argument("--arch", type=str, default="attn_deform_maskrcnn",
                        choices=["attn_deform_maskrcnn", "baseline_maskrcnn"],
                        help="Model architecture to train.")
    parser.add_argument("--split-mode", type=str, default="stratified", choices=["stratified", "cross_day", "random"],
                        help="3-way Train/Val/Test split strategy.")
    parser.add_argument("--val-days", nargs="+", default=["day_08"], help="Validation day(s) when split-mode=cross_day.")
    parser.add_argument("--test-days", nargs="+", default=["day_09"], help="Locked test day(s) when split-mode=cross_day.")
    # ---- Common-split workflow (shared by all models in the comparison) ----
    parser.add_argument("--xml", type=str, default=None,
                        help="Single CVAT XML with all days (e.g. annotations_all_days.xml). Overrides per-day XML discovery.")
    parser.add_argument("--img-dir", type=str, default=None,
                        help="Folder with the HSIE images, matched to XML names by file stem (e.g. images_hsie).")
    parser.add_argument("--split-json", type=str, default=None,
                        help="common_split.json from common/common_split.py. Overrides --split-mode.")
    parser.add_argument("--target-size", type=int, nargs=2, default=[1280, 960], metavar=("W", "H"),
                        help="Network input size (W H). Common protocol: 1280 960.")
    parser.add_argument("--out-dir", type=str, default=None,
                        help="Directory for checkpoint, manifest, calibration, history and curves.")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-copy-paste", action="store_true", help="Disable Copy-Paste rare-class augmentation.")
    parser.add_argument("--save-path", type=str, default=None, help="Output checkpoint path.")
    parser.add_argument("--resume", action="store_true",
                        help="Continue from <checkpoint>_last.pt in the output dir (e.g. after a Colab disconnect).")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    print(f"Executing {args.arch} training on: {device}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")

    root_dir = os.path.abspath(args.data_root) if args.data_root else resolve_project_root()
    if args.xml:
        xml_files = [os.path.abspath(args.xml)]
        if not os.path.exists(xml_files[0]):
            print(f"Error: XML not found: {xml_files[0]}")
            return
    else:
        xml_files = discover_canonical_xml_files(root_dir)
    if not xml_files:
        print(f"Error: No XML files found under {root_dir}.")
        return

    print(f"Using {len(xml_files)} annotation XML file(s):")
    for x in xml_files:
        print(f"  - {x}")

    target_size = tuple(args.target_size)
    print(f"Network input size (W x H): {target_size[0]} x {target_size[1]}")
    base_dataset = CanopyDataset(xml_source=xml_files, image_root_dir=root_dir, target_size=target_size,
                                 transforms=None, cache=True, image_dir=args.img_dir)
    eval_dataset = base_dataset
    # Wrapper for tensor conversion when computing val loss without duplicating RAM cache
    class _EvalTensorWrap(torch.utils.data.Dataset):
        def __init__(self, ds, idxs):
            self.ds, self.idxs = ds, idxs
        def __len__(self):
            return len(self.idxs)
        def __getitem__(self, i):
            img, tgt = self.ds[self.idxs[i]]
            return F.to_tensor(img), tgt

    if args.split_json:
        with open(args.split_json, "r", encoding="utf-8") as f:
            common = json.load(f)
        split_ids = {}
        for key in ("train", "val", "test"):
            idxs, missing = base_dataset.indices_for_names(common[key])
            if missing:
                print(f"Error: {len(missing)} '{key}' images of {args.split_json} are not in the XML, e.g. {missing[:3]}")
                return
            split_ids[key] = sorted(idxs)
        train_idx, val_idx, test_idx = split_ids["train"], split_ids["val"], split_ids["test"]
        if (set(train_idx) & set(val_idx)) or (set(train_idx) & set(test_idx)) or (set(val_idx) & set(test_idx)):
            print("Error: common split partitions overlap.")
            return
        unresolved = [base_dataset.get_image_meta(i)["raw_name"] for i in train_idx + val_idx + test_idx
                      if not os.path.exists(base_dataset.get_image_meta(i)["resolved_path"])]
        if unresolved:
            print(f"Error: {len(unresolved)} split images not found on disk, e.g. {unresolved[:3]} (check --img-dir)")
            return
        args.split_mode = "common_block"
        print(f"Loaded common split from {args.split_json}")
    else:
        train_idx, val_idx, test_idx = build_three_way_split(
            base_dataset,
            split_mode=args.split_mode,
            val_days=args.val_days,
            test_days=args.test_days,
            seed=args.seed,
        )
    train_counts = compute_split_class_stats(base_dataset, train_idx)
    val_counts = compute_split_class_stats(base_dataset, val_idx)
    test_counts = compute_split_class_stats(base_dataset, test_idx)

    print(f"\nLeak-free 3-way split ({args.split_mode}): {len(train_idx)} Train | {len(val_idx)} Val | {len(test_idx)} Locked Test")
    print(f"  Train instances: {dict(sorted(train_counts.items()))}")
    print(f"  Val instances:   {dict(sorted(val_counts.items()))}")
    print(f"  Test instances:  {dict(sorted(test_counts.items()))}  [LOCKED OUT OF TRAINING & CHECKPOINTING]")

    default_ckpt = "canopy_model2_attn_deform_maskrcnn.pth" if args.arch == "attn_deform_maskrcnn" else "canopy_maskrcnn_v2.pth"
    out_dir = os.path.abspath(args.out_dir) if args.out_dir else root_dir
    os.makedirs(out_dir, exist_ok=True)
    save_path = args.save_path or os.path.join(out_dir, default_ckpt)
    stem = os.path.splitext(save_path)[0]
    manifest_path = f"{stem}_split_manifest.json"
    save_split_manifest(base_dataset, xml_files, train_idx, val_idx, test_idx, manifest_path, args)
    print(f"Saved split manifest to: {manifest_path}")

    train_transforms = CanopyPhotometricAndFlip(flip_prob=0.5, jitter_prob=0.8, blur_prob=0.15)
    if args.no_copy_paste:
        train_ds = CopyPasteTrainDataset(base_dataset, train_idx, copy_paste_prob=0.0, max_paste=0, transforms=train_transforms)
    else:
        train_ds = CopyPasteTrainDataset(base_dataset, train_idx, copy_paste_prob=0.55, max_paste=2, transforms=train_transforms)

    val_ds = _EvalTensorWrap(base_dataset, val_idx)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    if args.arch == "attn_deform_maskrcnn":
        model = get_attention_deformable_maskrcnn(num_classes=7, pretrained=True)
        focal_weights = compute_class_balanced_weights(train_counts, num_classes=7)
        print(f"Activating Class-Balanced Focal Loss (gamma=1.5) with Train weights: {[round(w, 2) for w in focal_weights.tolist()]}")
        activate_focal_fastrcnn_loss(focal_weights, gamma=1.5)
    else:
        model = get_instance_segmentation_model(num_classes=7)

    configure_input_size(model, target_size)
    model.to(device)
    params = [p for p in model.parameters() if p.requires_grad]

    if args.arch == "attn_deform_maskrcnn":
        optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=1e-4)
        warmup_epochs = min(2, args.epochs)
        def lr_lambda(ep):
            if ep < warmup_epochs:
                return float(ep + 1) / float(max(1, warmup_epochs))
            progress = float(ep - warmup_epochs) / float(max(1, args.epochs - warmup_epochs))
            return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))
        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    else:
        optimizer = torch.optim.SGD(params, lr=0.0025, momentum=0.9, weight_decay=0.0005)
        lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=6, gamma=0.1)

    use_amp = torch.cuda.is_available()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_map = -1.0
    best_val_loss = float("inf")
    history = []
    start_epoch = 0
    last_path = f"{stem}_last.pt"
    if args.resume:
        if os.path.exists(last_path):
            state = torch.load(last_path, map_location=device, weights_only=False)
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            lr_scheduler.load_state_dict(state["scheduler"])
            scaler.load_state_dict(state["scaler"])
            start_epoch = int(state["epoch"])
            history = state["history"]
            best_val_map = float(state["best_val_map"])
            best_val_loss = float(state["best_val_loss"])
            print(f"Resumed from {os.path.basename(last_path)}: continuing at epoch {start_epoch + 1}/{args.epochs} "
                  f"(best Val Mask mAP@0.50 so far {max(best_val_map, 0) * 100:.2f}%)")
        else:
            print(f"--resume given but {last_path} not found; starting from scratch.")

    print(f"\nStarting training for {args.epochs} epochs (effective batch={args.batch_size * args.grad_accum})...")
    print("=" * 72)

    for epoch in range(start_epoch, args.epochs):
        t0 = time.time()
        model.train()
        train_loss = 0.0
        train_comp = defaultdict(float)
        optimizer.zero_grad()

        for step, (images, targets) in enumerate(train_loader):
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            with torch.amp.autocast("cuda", enabled=use_amp):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values()) / args.grad_accum
            for k, v in loss_dict.items():
                train_comp[k] += float(v.detach())

            scaler.scale(losses).backward()
            if ((step + 1) % args.grad_accum == 0) or (step + 1 == len(train_loader)):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(params, max_norm=10.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += losses.item() * args.grad_accum

        lr_scheduler.step()
        avg_train_loss = train_loss / max(len(train_loader), 1)

        # Validation Loss (torchvision detection models output loss dict only in train() mode).
        # Safe here: the ResNet backbone uses FrozenBatchNorm2d and the added blocks use GroupNorm,
        # so train() mode under no_grad() changes no statistics and no weights.
        model.train()
        val_loss = 0.0
        val_comp = defaultdict(float)
        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss_dict = model(images, targets)
                    losses = sum(loss for loss in loss_dict.values())
                val_loss += losses.item()
                for k, v in loss_dict.items():
                    val_comp[k] += float(v)
        avg_val_loss = val_loss / max(len(val_loader), 1)
        train_comp_avg = {k: v / max(len(train_loader), 1) for k, v in train_comp.items()}
        val_comp_avg = {k: v / max(len(val_loader), 1) for k, v in val_comp.items()}

        run_val_map = ((epoch + 1) % 2 == 0) or (epoch + 1 >= args.epochs - 4)
        val_box_map50, val_mask_map50 = None, None
        if run_val_map:
            val_box_map50, val_mask_map50, _ = evaluate_validation_map(model, base_dataset, val_idx, device)

        dt = time.time() - t0
        map_str = f" | Val Mask mAP@0.50: {val_mask_map50*100:.2f}% (Box: {val_box_map50*100:.2f}%)" if val_mask_map50 is not None else ""
        print(f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] ({dt:4.1f}s) - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}{map_str}")

        history.append({
            "epoch": epoch + 1,
            "train_loss": avg_train_loss,
            "val_loss": avg_val_loss,
            "val_box_map50": val_box_map50,
            "val_mask_map50": val_mask_map50,
            "train_loss_components": train_comp_avg,
            "val_loss_components": val_comp_avg,
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_time_s": dt,
        })
        with open(f"{stem}_training_history.json", "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)  # written every epoch so a Colab disconnect keeps the log

        # Select best checkpoint strictly by Validation Mask mAP@0.50 (with Val Loss fallback)
        improved = False
        if val_mask_map50 is not None:
            if val_mask_map50 > best_val_map + 1e-4 or (abs(val_mask_map50 - best_val_map) <= 1e-4 and avg_val_loss < best_val_loss):
                improved = True
        elif best_val_map < 0 and avg_val_loss < best_val_loss:
            improved = True

        if improved:
            if val_mask_map50 is not None:
                best_val_map = val_mask_map50
            best_val_loss = min(best_val_loss, avg_val_loss)
            torch.save(model.state_dict(), save_path)
            print(f"  --> Saved new best checkpoint to {os.path.basename(save_path)} (Val Mask mAP@0.50={max(best_val_map, 0)*100:.2f}%, Val Loss={avg_val_loss:.4f})")

        # Full training state every epoch, so --resume can continue after a disconnect
        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": lr_scheduler.state_dict(), "scaler": scaler.state_dict(),
            "epoch": epoch + 1, "history": history,
            "best_val_map": best_val_map, "best_val_loss": best_val_loss,
        }, last_path)

    # Calibrate optimal confidence thresholds on Validation split using the best saved checkpoint
    model.load_state_dict(torch.load(save_path, map_location=device, weights_only=True))
    val_box_map50, val_mask_map50, val_opt_thresh = evaluate_validation_map(model, base_dataset, val_idx, device)

    calib_path = f"{stem}_calibration.json"
    with open(calib_path, "w", encoding="utf-8") as f:
        json.dump({
            "val_box_map50": val_box_map50,
            "val_mask_map50": val_mask_map50,
            "optimal_thresholds": {str(k): v for k, v in val_opt_thresh.items()},
        }, f, indent=2)

    hist_path = f"{stem}_training_history.json"
    with open(hist_path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    plot_training_history(history, f"{stem}_training_curves.png")

    print("=" * 72)
    print(f"Training complete! Best Validation Mask mAP@0.50: {val_mask_map50*100:.2f}%")
    print(f"Validation-calibrated thresholds: {val_opt_thresh}")
    print(f"Now run independent evaluation on the Locked Test Set:")
    print(f"  python test_model.py --arch {args.arch} --weights \"{save_path}\" --manifest \"{manifest_path}\" --calibration \"{calib_path}\" --out-dir \"{os.path.join(out_dir, 'test_results')}\"")
    print(f"  python export_coco_predictions.py --arch {args.arch} --weights \"{save_path}\" --manifest \"{manifest_path}\" --split test --out \"{os.path.join(out_dir, 'predictions_test.json')}\"")


if __name__ == "__main__":
    main()
