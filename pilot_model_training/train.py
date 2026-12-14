import os
import glob
import json
import argparse
import torch
import torchvision.transforms.functional as F
from torch.utils.data import DataLoader, Subset
from dataset import CanopyDataset
from model import get_instance_segmentation_model


class ToTensor:
    def __call__(self, image, target):
        return F.to_tensor(image), target


def collate_fn(batch):
    return tuple(zip(*batch))


def resolve_project_root():
    """Detects project root from repo checkout, code/, or local D:\\canopy_project workspace."""
    for candidate in (".", "..", r"D:\canopy_project"):
        if os.path.exists(os.path.join(candidate, "dataset_processed")):
            return os.path.abspath(candidate)
    return os.path.abspath(".")


def discover_xml_files(root_dir, include_nested=True):
    """Finds root CVAT XMLs and optionally nested dataset_day_* XMLs."""
    xml_files = sorted(glob.glob(os.path.join(root_dir, "*.xml")))
    if include_nested:
        nested = sorted(glob.glob(os.path.join(root_dir, "dataset_day_*", "**", "*.xml"), recursive=True))
        seen = {os.path.abspath(p) for p in xml_files}
        for p in nested:
            ap = os.path.abspath(p)
            if ap not in seen:
                xml_files.append(p)
                seen.add(ap)
    return sorted(xml_files)


def build_three_way_split(dataset, split_mode="cross_day", train_ratio=0.70, val_ratio=0.15,
                          val_days=("day_08",), test_days=("day_01", "day_05.1", "day_09"), seed=42):
    """Partitions dataset into strictly disjoint Train, Val (checkpointing), and Test (locked holdout) indices."""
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

    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=generator).tolist()
    n_train = int(train_ratio * total)
    n_val = int(val_ratio * total)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]
    return train_idx, val_idx, test_idx


def save_split_manifest(dataset, train_idx, val_idx, test_idx, out_path, args):
    """Writes reproducible Train/Val/Test partition manifest so test_model.py never touches Train/Val."""
    manifest = {
        "split_mode": args.split_mode,
        "seed": args.seed,
        "counts": {
            "total": len(dataset),
            "train": len(train_idx),
            "val": len(val_idx),
            "test": len(test_idx),
        },
        "train": [dataset.get_image_meta(i)["raw_name"] for i in train_idx],
        "val": [dataset.get_image_meta(i)["raw_name"] for i in val_idx],
        "test": [dataset.get_image_meta(i)["raw_name"] for i in test_idx],
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Train Canopy Mask R-CNN with leak-free 3-way Train/Val/Test split.")
    parser.add_argument("--data-root", type=str, default=None, help="Dataset root directory (auto-detected if omitted).")
    parser.add_argument("--split-mode", type=str, default="cross_day", choices=["cross_day", "random"],
                        help="Partition strategy: 'cross_day' holds out full capture days; 'random' uses 70/15/15.")
    parser.add_argument("--val-days", nargs="+", default=["day_08"], help="Day tags reserved for validation checkpointing.")
    parser.add_argument("--test-days", nargs="+", default=["day_01", "day_05.1", "day_09"],
                        help="Day tags strictly locked out as unseen test set.")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=0.0025)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save-path", type=str, default=None, help="Output checkpoint path.")
    args = parser.parse_args()

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Executing training on: {device}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")

    root_dir = os.path.abspath(args.data_root) if args.data_root else resolve_project_root()
    xml_files = discover_xml_files(root_dir, include_nested=True)
    if not xml_files:
        print(f"Error: No XML files found under {root_dir}.")
        return

    print(f"Discovered {len(xml_files)} annotation XML files:")
    for x in xml_files:
        print(f"  - {os.path.relpath(x, root_dir)}")

    dataset = CanopyDataset(
        xml_source=xml_files,
        image_root_dir=root_dir,
        target_size=(1024, 768),
        transforms=ToTensor()
    )
    if len(dataset) == 0:
        print("Error: Dataset is empty. Check XML paths.")
        return

    train_idx, val_idx, test_idx = build_three_way_split(
        dataset,
        split_mode=args.split_mode,
        val_days=args.val_days,
        test_days=args.test_days,
        seed=args.seed,
    )
    print(
        f"Leak-free split ({args.split_mode}): "
        f"{len(train_idx)} Train | {len(val_idx)} Val (checkpointing) | {len(test_idx)} Locked Test"
    )

    save_path = args.save_path or os.path.join(root_dir, "canopy_maskrcnn.pth")
    manifest_path = os.path.splitext(save_path)[0] + "_split_manifest.json"
    save_split_manifest(dataset, train_idx, val_idx, test_idx, manifest_path, args)
    print(f"Saved split manifest to: {manifest_path}")

    train_set = Subset(dataset, train_idx)
    val_set = Subset(dataset, val_idx)

    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate_fn)

    # 7 classes: 1 background + 6 canopy instances
    model = get_instance_segmentation_model(num_classes=7)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=0.0005)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=6, gamma=0.1)

    best_loss = float('inf')

    print(f"\nStarting training for {args.epochs} epochs...")
    print("=" * 60)

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0.0

        for images, targets in train_loader:
            images = [img.to(device) for img in images]
            targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())

            optimizer.zero_grad()
            losses.backward()
            optimizer.step()

            train_loss += losses.item()

        lr_scheduler.step()
        avg_train_loss = train_loss / max(len(train_loader), 1)

        # Validation Loss (torchvision detection models return loss dict only in train() mode)
        val_loss = 0.0
        with torch.no_grad():
            for images, targets in val_loader:
                images = [img.to(device) for img in images]
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
                val_loss += losses.item()

        avg_val_loss = val_loss / max(len(val_loader), 1)
        print(f"Epoch [{epoch + 1:02d}/{args.epochs:02d}] - Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        if avg_val_loss < best_loss:
            best_loss = avg_val_loss
            torch.save(model.state_dict(), save_path)
            print(f"  --> Best model updated and saved to {save_path} (Val Loss: {best_loss:.4f})")

    print("=" * 60)
    print(f"Training complete! Best model checkpoint saved to: {save_path}")
    print(f"Evaluate strictly on the held-out test set using: python test_model.py")


if __name__ == '__main__':
    main()
