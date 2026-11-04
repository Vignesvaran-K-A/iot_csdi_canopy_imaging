import os
import sys
import glob
import argparse
import torch
import numpy as np
from PIL import Image
import torchvision.transforms.functional as F
from tqdm import tqdm
from model import get_instance_segmentation_model
from dataset import CanopyDataset

# Measures overlap between bounding boxes (gt and predicted boxes)
def box_iou(b1, b2):
    x1 = torch.max(b1[:, None, 0], b2[None, :, 0])
    y1 = torch.max(b1[:, None, 1], b2[None, :, 1])
    x2 = torch.min(b1[:, None, 2], b2[None, :, 2])
    y2 = torch.min(b1[:, None, 3], b2[None, :, 3])
    inter = (x2 - x1).clamp(min=0) * (y2 - y1).clamp(min=0)
    area1 = (b1[:, 2] - b1[:, 0]) * (b1[:, 3] - b1[:, 1])
    area2 = (b2[:, 2] - b2[:, 0]) * (b2[:, 3] - b2[:, 1])
    union = area1[:, None] + area2[None, :] - inter
    return inter / (union + 1e-6)

def resolve_project_root():
    """Detects whether script is running inside code/ or project root."""
    if os.path.exists("dataset_processed"):
        return "."
    if os.path.exists(os.path.join("..", "dataset_processed")):
        return ".."
    if os.path.exists(r"D:\canopy_project"):
        return r"D:\canopy_project"
    return "."

def main():
    parser = argparse.ArgumentParser(description="Evaluate Canopy Mask R-CNN model performance.")
    parser.add_argument('--split', type=str, default='test', choices=['test', 'train_val', 'all'],
                        help="Dataset partition to evaluate: 'test' (15% held-out unseen set), 'train_val' (85% train set), or 'all' (100%). Default: 'test'")
    parser.add_argument('--conf', type=float, default=0.5, help="Confidence threshold (default: 0.5)")
    parser.add_argument('--iou', type=float, default=0.5, help="IoU threshold for true positive match (default: 0.5)")
    parser.add_argument('--seed', type=int, default=42, help="Random seed for matching training split (default: 42)")
    args = parser.parse_args()

    device = torch.device('cuda') if torch.cuda.is_available() else torch.device('cpu')
    print(f"Running evaluation on: {device}")

    root_dir = resolve_project_root()
    weights_path = os.path.join(root_dir, "canopy_maskrcnn.pth")
    if not os.path.exists(weights_path):
        print(f"Error: Weights file {weights_path} not found.")
        return

    # Load Model
    model = get_instance_segmentation_model(num_classes=7)
    model.load_state_dict(torch.load(weights_path, map_location=device, weights_only=True))
    model.to(device)
    model.eval()

    # Load Annotations
    xml_files = sorted(glob.glob(os.path.join(root_dir, "*.xml")))
    if not xml_files:
        print(f"Error: No XML files found in {root_dir}")
        return

    dataset = CanopyDataset(xml_source=xml_files, image_root_dir=root_dir, target_size=(1024, 768))

    # Exact reproducible 85% Train/Val - 15% Test split matching train.py
    generator = torch.Generator().manual_seed(args.seed)
    train_size = int(0.85 * len(dataset))
    test_size = len(dataset) - train_size
    train_set, test_set = torch.utils.data.random_split(dataset, [train_size, test_size], generator=generator)

    if args.split == 'test':
        eval_indices = list(test_set.indices)
        split_desc = f"15% HELD-OUT TEST SET ({len(eval_indices)} unseen images)"
    elif args.split == 'train_val':
        eval_indices = list(train_set.indices)
        split_desc = f"85% TRAINING/VALIDATION SET ({len(eval_indices)} images)"
    else:
        eval_indices = list(range(len(dataset)))
        split_desc = f"FULL DATASET ({len(eval_indices)} images)"

    print(f"\nTotal collected images across all days: {len(dataset)}")
    print(f"Dataset Partitioning: {train_size} Train/Val (85%) | {test_size} Test (15%) [Seed: {args.seed}]")
    print(f"Evaluating Partition: {split_desc}")
    print(f"Thresholds: Confidence >= {args.conf}, IoU >= {args.iou}\n")

    class_names = ['background', 'leaf', 'flower', 'bud', 'pre_mature_pod', 'mature_pod', 'post_mature_pod']
    
    total_gt = {i: 0 for i in range(1, 7)}
    tp_count = {i: 0 for i in range(1, 7)}
    fp_count = {i: 0 for i in range(1, 7)}
    
    flower_leaf_collisions = 0
    flower_count_with_preds = 0
    confusion = np.zeros((7, 7), dtype=int)

    with torch.no_grad():
        for idx in tqdm(eval_indices, desc=f"Evaluating ({args.split})"):
            img_pil, target = dataset[idx]
            gt_boxes = target['boxes'].to(device)
            gt_labels = target['labels'].to(device)

            for lbl in gt_labels:
                total_gt[lbl.item()] += 1

            img_t = F.to_tensor(img_pil).unsqueeze(0).to(device)
            preds = model(img_t)[0]

            # Filter with specified confidence threshold
            conf_mask = preds['scores'] >= args.conf
            pred_boxes = preds['boxes'][conf_mask]
            pred_labels = preds['labels'][conf_mask]

            # Check cross-class flower/leaf collision
            f_idx = (pred_labels == 2).nonzero(as_tuple=True)[0]
            l_idx = (pred_labels == 1).nonzero(as_tuple=True)[0]
            if len(f_idx) > 0:
                flower_count_with_preds += 1
                if len(l_idx) > 0:
                    f_ious = box_iou(pred_boxes[f_idx], pred_boxes[l_idx])
                    if (f_ious > 0.35).any():
                        flower_leaf_collisions += 1

            if len(gt_boxes) == 0:
                for pl in pred_labels:
                    fp_count[pl.item()] += 1
                continue

            if len(pred_boxes) == 0:
                for gl in gt_labels:
                    confusion[gl.item(), 0] += 1
                continue

            ious = box_iou(gt_boxes, pred_boxes)
            matched_preds = set()
            for g_i in range(len(gt_boxes)):
                g_lbl = gt_labels[g_i].item()
                best_iou, best_p = 0.0, -1
                for p_i in range(len(pred_boxes)):
                    if p_i not in matched_preds and ious[g_i, p_i] > best_iou:
                        best_iou = ious[g_i, p_i].item()
                        best_p = p_i

                if best_iou >= args.iou and best_p >= 0:
                    p_lbl = pred_labels[best_p].item()
                    matched_preds.add(best_p)
                    confusion[g_lbl, p_lbl] += 1
                    if p_lbl == g_lbl:
                        tp_count[g_lbl] += 1
                    else:
                        fp_count[p_lbl] += 1
                else:
                    confusion[g_lbl, 0] += 1

            # Count unmatched predictions as false positives
            for p_i in range(len(pred_boxes)):
                if p_i not in matched_preds:
                    fp_count[pred_labels[p_i].item()] += 1

    print("\n" + "=" * 65)
    print(f"   MODEL EVALUATION RESULTS - {split_desc.upper()}")
    print(f"                 (IoU >= {args.iou}, Conf >= {args.conf})")
    print("=" * 65)
    print(f"{'Class Name':18s} | {'GT Count':8s} | {'TP':5s} | {'FP':5s} | {'Recall':8s} | {'Precision':9s}")
    print("-" * 65)
    for i in range(1, 7):
        gt = total_gt[i]
        tp = tp_count[i]
        fp = fp_count[i]
        rec = (tp / gt * 100) if gt > 0 else 0
        prec = (tp / (tp + fp) * 100) if (tp + fp) > 0 else 0
        print(f"{class_names[i]:18s} | {gt:8d} | {tp:5d} | {fp:5d} | {rec:7.1f}% | {prec:8.1f}%")
    print("=" * 65)
    
    print("\n--- Key Diagnostics ---")
    print(f"Total test images with predicted flowers: {flower_count_with_preds}")
    leaf_collision_pct = (flower_leaf_collisions / max(flower_count_with_preds, 1)) * 100
    print(f"Images where flower was also predicted as a LEAF: {flower_leaf_collisions} ({leaf_collision_pct:.1f}%)")
    
    print("\n--- Confusion Breakdown (Ground Truth -> Predicted Class) ---")
    header = "GT \\ Pred        |" + "".join([f"{cn[:7]:>8s}" for cn in ['Missed'] + class_names[1:]])
    print(header)
    print("-" * len(header))
    for i in range(1, 7):
        row_str = f"{class_names[i]:16s} |"
        for j in range(7):
            row_str += f"{confusion[i, j]:8d}"
        print(row_str)

if __name__ == '__main__':
    main()
