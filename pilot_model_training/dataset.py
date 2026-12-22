import os
import glob
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from PIL import Image

# Robust mapping to handle all XML annotation spelling variations
LABEL_MAP = {
    "__background__": 0,
    "leaf": 1,
    "flower": 2,
    "bud": 3,
    "pre-mature-pod": 4,
    "pre_mature_pod": 4,
    "pre-mature pod": 4,
    "pre mature pod": 4,
    "pre_mature": 4,
    "pre-mature": 4,
    "pre mature": 4,
    "premature": 4,
    "mature_pod": 5,
    "mature-pod": 5,
    "mature pod": 5,
    "mature": 5,
    "post_mature_pod": 6,
    "post-mature-pod": 6,
    "post mature pod": 6,
    "post mature": 6,
    "post-mature": 6,
    "post_mature": 6,
    "postmature": 6,
}

class CanopyDataset(Dataset):
    def __init__(self, xml_source, image_root_dir, target_size=(1024, 768), transforms=None, cache=False, image_dir=None):
        # image_dir (optional): flat/nested folder of images matched by FILE STEM (e.g. Colab 'images_hsie/').
        # Used for the common-split workflow where one annotations_all_days.xml is shared by all models.
        self.image_dir = image_dir
        self._stem_index = {}
        if image_dir and os.path.isdir(image_dir):
            for root_dir, _, files in os.walk(image_dir):
                for fname in files:
                    if fname.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")):
                        self._stem_index[os.path.splitext(fname)[0]] = os.path.join(root_dir, fname)
            print(f"Indexed {len(self._stem_index)} images by stem under {image_dir}")
        self.image_root_dir = image_root_dir
        self.target_size = target_size
        self.transforms = transforms
        self.cache_enabled = cache
        self._cache = {}
        self.images = []
        self.image_sources = []
        self._filename_index = self._build_filename_index()

        if isinstance(xml_source, list):
            xml_files = xml_source
        elif os.path.isdir(xml_source):
            xml_files = sorted(glob.glob(os.path.join(xml_source, "*.xml")))
        else:
            xml_files = [xml_source]

        print(f"Loading annotations from {len(xml_files)} file(s)...")

        for xml_file in xml_files:
            if not os.path.exists(xml_file):
                continue
            tree = ET.parse(xml_file)
            root = tree.getroot()
            for img in root.findall('image'):
                # Include images even if empty (for background learning)
                self.images.append(img)
                self.image_sources.append(os.path.basename(xml_file))

        print(f"Total images collected across datasets: {len(self.images)}")

    def _build_filename_index(self):
        """Indexes image files under dataset_processed and processed_images for fallback path lookup."""
        index = {}
        for folder in ("dataset_processed", "processed_images"):
            search_dir = os.path.join(self.image_root_dir, folder)
            if not os.path.isdir(search_dir):
                continue
            for root_dir, _, files in os.walk(search_dir):
                for fname in files:
                    if fname.lower().endswith((".png", ".jpg", ".jpeg")):
                        index.setdefault(fname, []).append(os.path.join(root_dir, fname))
        return index

    def _resolve_image_path(self, raw_name):
        """Resolves an XML image path across dataset_processed, processed_images, and nested day archives."""
        norm_name = raw_name.replace('\\', '/')
        if self._stem_index:
            stem = os.path.splitext(os.path.basename(norm_name))[0]
            if stem in self._stem_index:
                return self._stem_index[stem]
        candidate1 = os.path.join(self.image_root_dir, norm_name)
        if os.path.exists(candidate1):
            return candidate1

        alt_name = norm_name.replace("dataset_processed", "processed_images")
        candidate2 = os.path.join(self.image_root_dir, alt_name)
        if os.path.exists(candidate2):
            return candidate2

        base_name = os.path.basename(norm_name)
        matches = self._filename_index.get(base_name, [])
        if matches:
            parts = [p for p in norm_name.split('/') if p.startswith('day_')]
            if parts:
                for m in matches:
                    if parts[0] in m.replace('\\', '/'):
                        return m
            return matches[0]

        return candidate1

    @staticmethod
    def _infer_day_tag(raw_name, resolved_path, xml_source):
        """Extracts canonical day tag (e.g. 'day_11') from path or XML filename."""
        import re
        for text in (raw_name, resolved_path.replace('\\', '/'), xml_source):
            m = re.search(r'day[_\s-]*(\d+(?:\.\d+)?)', text.lower())
            if m:
                num = m.group(1)
                if '.' in num:
                    whole, frac = num.split('.', 1)
                    return f"day_{int(whole):02d}.{frac}"
                return f"day_{int(num):02d}"
        return "unknown_day"

    def get_image_meta(self, idx):
        """Returns source metadata for a dataset entry without loading tensors."""
        img_node = self.images[idx]
        raw_name = img_node.attrib['name'].replace('\\', '/')
        resolved = self._resolve_image_path(raw_name)
        day_tag = self._infer_day_tag(raw_name, resolved, self.image_sources[idx])
        return {
            "idx": idx,
            "raw_name": raw_name,
            "file_name": os.path.basename(raw_name),
            "day_tag": day_tag,
            "xml_source": self.image_sources[idx],
            "resolved_path": resolved,
        }

    def indices_for_names(self, names):
        """Maps XML image names (or file stems) from a common split JSON to dataset indices (matched by stem)."""
        stem_to_idx = {}
        for i, img_node in enumerate(self.images):
            stem = os.path.splitext(os.path.basename(img_node.attrib['name'].replace('\\', '/')))[0]
            stem_to_idx.setdefault(stem, i)
        idxs, missing = [], []
        for n in names:
            stem = os.path.splitext(os.path.basename(str(n).replace('\\', '/')))[0]
            if stem in stem_to_idx:
                idxs.append(stem_to_idx[stem])
            else:
                missing.append(n)
        return idxs, missing

    def __len__(self):
        return len(self.images)

    def _load_raw_sample(self, idx):
        if self.cache_enabled and idx in self._cache:
            cached_img, cached_target = self._cache[idx]
            return cached_img.copy(), {k: v.clone() for k, v in cached_target.items()}

        img_node = self.images[idx]
        raw_name = img_node.attrib['name'].replace('\\', '/')
        img_path = self._resolve_image_path(raw_name)

        orig_w = int(img_node.attrib['width'])
        orig_h = int(img_node.attrib['height'])

        img = Image.open(img_path).convert("RGB")
        target_w, target_h = self.target_size
        img = img.resize((target_w, target_h), Image.BILINEAR)

        scale_x = target_w / orig_w
        scale_y = target_h / orig_h

        boxes = []
        labels = []
        masks = []

        for poly in img_node.findall('polygon'):
            label_name = poly.attrib['label'].strip().lower()
            if label_name not in LABEL_MAP:
                continue

            class_id = LABEL_MAP[label_name]
            pts_raw = poly.attrib['points'].strip().split(';')
            poly_pts = []
            for pt in pts_raw:
                if pt:
                    x, y = map(float, pt.split(','))
                    poly_pts.append([x * scale_x, y * scale_y])

            pts_array = np.array(poly_pts, dtype=np.int32)
            if len(pts_array) < 3:
                continue

            mask = np.zeros((target_h, target_w), dtype=np.uint8)
            cv2.fillPoly(mask, [pts_array], 1)

            xmin, ymin = np.min(pts_array[:, 0]), np.min(pts_array[:, 1])
            xmax, ymax = np.max(pts_array[:, 0]), np.max(pts_array[:, 1])

            if xmax > xmin and ymax > ymin:
                boxes.append([xmin, ymin, xmax, ymax])
                labels.append(class_id)
                masks.append(mask)

        # Handle images with zero valid annotations (empty images / background)
        if len(boxes) == 0:
            boxes = torch.zeros((0, 4), dtype=torch.float32)
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = torch.zeros((0, target_h, target_w), dtype=torch.uint8)
            area = torch.zeros((0,), dtype=torch.float32)
        else:
            boxes = torch.as_tensor(boxes, dtype=torch.float32)
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = torch.as_tensor(np.array(masks), dtype=torch.uint8)
            area = (boxes[:, 3] - boxes[:, 1]) * (boxes[:, 2] - boxes[:, 0])

        target = {
            "boxes": boxes,
            "labels": labels,
            "masks": masks,
            "image_id": torch.tensor([idx]),
            "area": area,
            "iscrowd": torch.zeros((len(labels),), dtype=torch.int64)
        }

        if self.cache_enabled:
            self._cache[idx] = (img.copy(), {k: v.clone() for k, v in target.items()})
        return img, target

    def __getitem__(self, idx):
        img, target = self._load_raw_sample(idx)
        if self.transforms is not None:
            img, target = self.transforms(img, target)
        return img, target
