import random
import numpy as np
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as F
from torch.utils.data import Dataset
from PIL import Image, ImageFilter


def _compute_iou_1_to_many(box, boxes):
    """Computes IoU between a single [4] box and [N, 4] boxes."""
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.maximum(x2 - x1, 0.0) * np.maximum(y2 - y1, 0.0)
    area_b = max((box[2] - box[0]) * (box[3] - box[1]), 1e-6)
    area_bs = np.maximum((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1]), 1e-6)
    return inter / (area_b + area_bs - inter + 1e-6)


class CanopyPhotometricAndFlip:
    """Training-only photometric jitter + synchronized horizontal flip for boxes and masks."""

    def __init__(self, flip_prob=0.5, jitter_prob=0.8, blur_prob=0.15):
        self.flip_prob = flip_prob
        self.jitter_prob = jitter_prob
        self.blur_prob = blur_prob
        self.jitter = T.ColorJitter(brightness=0.20, contrast=0.20, saturation=0.15, hue=0.03)

    def __call__(self, image, target):
        if random.random() < self.jitter_prob:
            image = self.jitter(image)
        if random.random() < self.blur_prob:
            image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.9)))

        if random.random() < self.flip_prob:
            w, _ = image.size
            image = image.transpose(Image.FLIP_LEFT_RIGHT)
            boxes = target["boxes"].clone()
            if len(boxes) > 0:
                x1 = boxes[:, 0].clone()
                x2 = boxes[:, 2].clone()
                boxes[:, 0] = w - x2
                boxes[:, 2] = w - x1
                target["boxes"] = boxes
            masks = target["masks"]
            if len(masks) > 0:
                target["masks"] = torch.flip(masks, dims=[2])

        return F.to_tensor(image), target


class CopyPasteTrainDataset(Dataset):
    """
    Training-only wrapper that builds a rare-class donor bank strictly from `train_indices`
    (zero Val/Test leakage) and performs non-overlapping Copy-Paste augmentation + transforms.
    """

    def __init__(
        self,
        base_dataset,
        train_indices,
        rare_classes=(2, 6, 4, 5),
        class_sampling_weights=None,
        copy_paste_prob=0.55,
        max_paste=2,
        transforms=None,
    ):
        self.base_dataset = base_dataset
        self.train_indices = list(train_indices)
        self.rare_classes = set(rare_classes)
        self.class_sampling_weights = class_sampling_weights or {2: 4.0, 6: 4.0, 4: 1.5, 5: 1.5}
        self.copy_paste_prob = copy_paste_prob
        self.max_paste = max_paste
        self.transforms = transforms
        self.donors = self._build_donor_bank()

    def _build_donor_bank(self):
        donors = []
        print(f"Building Copy-Paste donor bank strictly from {len(self.train_indices)} Train images...")
        for ds_idx in self.train_indices:
            img_pil, target = self.base_dataset[ds_idx]
            boxes = target["boxes"].numpy()
            labels = target["labels"].numpy()
            masks = target["masks"].numpy()
            for b, lbl, m in zip(boxes, labels, masks):
                lbl = int(lbl)
                if lbl not in self.rare_classes:
                    continue
                x1, y1, x2, y2 = map(int, b)
                if x2 - x1 < 8 or y2 - y1 < 8:
                    continue
                crop_img = img_pil.crop((x1, y1, x2, y2))
                crop_mask = m[y1:y2, x1:x2].astype(np.uint8)
                if crop_mask.sum() < 20:
                    continue
                donors.append({
                    "label": lbl,
                    "crop_img": crop_img,
                    "crop_mask": crop_mask,
                    "weight": self.class_sampling_weights.get(lbl, 1.0),
                })
        print(f"  -> Collected {len(donors)} rare-class donor instances for Copy-Paste.")
        return donors

    def __len__(self):
        return len(self.train_indices)

    def _sample_donor(self):
        weights = [d["weight"] for d in self.donors]
        return random.choices(self.donors, weights=weights, k=1)[0]

    def __getitem__(self, idx):
        ds_idx = self.train_indices[idx]
        img_pil, target = self.base_dataset[ds_idx]

        boxes = target["boxes"].clone()
        labels = target["labels"].clone()
        masks = target["masks"].clone()

        if self.donors and random.random() < self.copy_paste_prob:
            img_np = np.array(img_pil).copy()
            h_img, w_img = img_np.shape[:2]
            existing_boxes = boxes.numpy().tolist()
            new_boxes, new_labels, new_masks = [], [], []

            n_paste = random.randint(1, self.max_paste)
            for _ in range(n_paste):
                donor = self._sample_donor()
                scale = random.uniform(0.85, 1.12)
                dw, dh = donor["crop_img"].size
                nw = max(8, min(int(dw * scale), w_img - 16))
                nh = max(8, min(int(dh * scale), h_img - 16))

                patch_pil = donor["crop_img"].resize((nw, nh), Image.BILINEAR)
                mask_pil = Image.fromarray(donor["crop_mask"] * 255).resize((nw, nh), Image.NEAREST)
                if random.random() < 0.5:
                    patch_pil = patch_pil.transpose(Image.FLIP_LEFT_RIGHT)
                    mask_pil = mask_pil.transpose(Image.FLIP_LEFT_RIGHT)

                patch_np = np.array(patch_pil)
                mask_np = (np.array(mask_pil) > 127).astype(np.uint8)
                if mask_np.sum() < 16:
                    continue

                placed = False
                cur_boxes_np = np.array(existing_boxes + new_boxes, dtype=np.float32) if (existing_boxes or new_boxes) else np.zeros((0, 4), dtype=np.float32)
                for _attempt in range(10):
                    px = random.randint(0, max(0, w_img - nw))
                    py = random.randint(0, max(0, h_img - nh))
                    cand_box = np.array([px, py, px + nw, py + nh], dtype=np.float32)
                    if len(cur_boxes_np) == 0 or _compute_iou_1_to_many(cand_box, cur_boxes_np).max() < 0.15:
                        roi = img_np[py:py + nh, px:px + nw]
                        m_bool = mask_np.astype(bool)
                        roi[m_bool] = patch_np[m_bool]
                        img_np[py:py + nh, px:px + nw] = roi

                        full_mask = np.zeros((h_img, w_img), dtype=np.uint8)
                        full_mask[py:py + nh, px:px + nw] = mask_np
                        ys, xs = np.where(full_mask > 0)
                        if len(xs) > 0 and xs.max() > xs.min() and ys.max() > ys.min():
                            new_boxes.append([float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())])
                            new_labels.append(donor["label"])
                            new_masks.append(full_mask)
                            placed = True
                        break
                if not placed:
                    continue

            if new_boxes:
                img_pil = Image.fromarray(img_np)
                nb_t = torch.tensor(new_boxes, dtype=torch.float32)
                nl_t = torch.tensor(new_labels, dtype=torch.int64)
                nm_t = torch.from_numpy(np.stack(new_masks, axis=0)).to(torch.uint8)

                boxes = torch.cat([boxes, nb_t], dim=0) if len(boxes) > 0 else nb_t
                labels = torch.cat([labels, nl_t], dim=0) if len(labels) > 0 else nl_t
                masks = torch.cat([masks, nm_t], dim=0) if len(masks) > 0 else nm_t

        area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0]) if len(boxes) > 0 else torch.zeros((0,), dtype=torch.float32)
        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": target["image_id"],
            "area": area,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64),
        }

        if self.transforms is not None:
            return self.transforms(img_pil, target)
        return F.to_tensor(img_pil), target
