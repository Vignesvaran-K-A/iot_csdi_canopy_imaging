"""
Common frozen Train / Val / Locked-Test split shared by ALL models in the comparison
(Model 1: YOLO baseline, Model 2: Attention-Deformable Mask R-CNN, Model 3: CanopySeg-Net).

It reproduces the block split used for the archived ConvNeXt hybrid run exactly
(same algorithm, same seeds), so the partition is 264 / 55 / 54 images on the
373-image annotations_all_days.xml.

Block split = consecutive images (same capture session) stay in the same split,
which prevents near-duplicate frames leaking from train into test.

Usage
-----
  # Build the split from the annotations (deterministic):
  python common_split.py make --xml annotations_all_days.xml --img_dir images_hsie --out common_split.json

  # OR convert an existing Model-3 runs/hsie/splits.json into the common format:
  python common_split.py convert --splits runs/hsie/splits.json --xml annotations_all_days.xml --out common_split.json

  # Print the class counts of an existing common split:
  python common_split.py show --split common_split.json --xml annotations_all_days.xml
"""
import argparse
import json
import os
import xml.etree.ElementTree as ET

import numpy as np

# Canonical class order for the whole project (ids 1..6, 0 = background).
CLASS_ORDER = ["leaf", "flower", "bud", "pre_mature_pod", "mature_pod", "post_mature_pod"]

_ALIASES = {
    "premature_pod": "pre_mature_pod",
    "postmature_pod": "post_mature_pod",
    "pre_mature": "pre_mature_pod",
    "premature": "pre_mature_pod",
    "mature": "mature_pod",
    "post_mature": "post_mature_pod",
    "postmature": "post_mature_pod",
}
IMG_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")


def norm_label(s):
    s = s.strip().lower().replace("-", "_").replace(" ", "_")
    return _ALIASES.get(s, s)


def stem_of(name):
    return os.path.splitext(os.path.basename(name.replace("\\", "/")))[0]


def index_images(img_dir):
    files = {}
    for root, _, fs in os.walk(img_dir):
        for f in fs:
            if f.lower().endswith(IMG_EXTS):
                files[os.path.splitext(f)[0]] = os.path.join(root, f)
    return files


def load_records(xml_path, img_dir=None):
    """Parses CVAT-for-images 1.1 XML. If img_dir is given, images missing on disk are dropped
    (same behaviour as the Model-3 loader, so the split is reproduced exactly)."""
    files = index_images(img_dir) if img_dir else None
    records, missing, unknown = [], [], set()
    for img in ET.parse(xml_path).getroot().iter("image"):
        name = img.get("name")
        if files is not None and stem_of(name) not in files:
            missing.append(name)
            continue
        counts = np.zeros(len(CLASS_ORDER), dtype=int)
        for p in img.iter("polygon"):
            lab = norm_label(p.get("label"))
            if lab not in CLASS_ORDER:
                unknown.add(p.get("label"))
                continue
            if len(p.get("points").split(";")) >= 3:
                counts[CLASS_ORDER.index(lab)] += 1
        records.append({"name": name, "counts": counts})
    if missing:
        print(f"WARNING: {len(missing)} XML images not found in img_dir, e.g. {missing[:3]}")
    if unknown:
        print(f"WARNING: unknown labels skipped: {unknown}")
    print(f"Loaded {len(records)} annotated images from {os.path.basename(xml_path)}")
    return records


def make_block_split(records, block=6, tries=3000):
    """Identical algorithm to the archived Model-3 make_splits():
    sort by name -> blocks of `block` consecutive images -> 3000 seeded permutations ->
    keep the one where val and test contain the most instances of their rarest class."""
    recs = sorted(records, key=lambda r: r["name"])
    blocks = [recs[i:i + block] for i in range(0, len(recs), block)]
    bc = np.array([sum((r["counts"] for r in b), np.zeros(len(CLASS_ORDER), dtype=int)) for b in blocks])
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
    out = {key: [r["name"] for bi in idx for r in blocks[bi]] for key, idx in zip(["train", "val", "test"], best)}
    return out, int(best_score)


def split_counts(records, split):
    by_name = {r["name"]: r for r in records}
    res = {}
    for key in ("train", "val", "test"):
        c = np.zeros(len(CLASS_ORDER), dtype=int)
        for nm in split[key]:
            if nm in by_name:
                c += by_name[nm]["counts"]
        res[key] = {"images": len(split[key]), **{k: int(v) for k, v in zip(CLASS_ORDER, c)}}
    return res


def check_disjoint(split):
    tr, va, te = (set(stem_of(n) for n in split[k]) for k in ("train", "val", "test"))
    overlap = (tr & va) | (tr & te) | (va & te)
    if overlap:
        raise SystemExit(f"ERROR: {len(overlap)} images appear in more than one split, e.g. {sorted(overlap)[:3]}")


def print_counts(counts):
    print(f"{'split':6s} {'images':>6s} " + " ".join(f"{c[:12]:>12s}" for c in CLASS_ORDER))
    for key in ("train", "val", "test"):
        row = counts[key]
        print(f"{key:6s} {row['images']:6d} " + " ".join(f"{row[c]:12d}" for c in CLASS_ORDER))


def write_split(path, split, counts, xml_path, block, score, source):
    payload = {
        "description": "Common frozen block split shared by all models (Train / Val / Locked Test).",
        "source": source,
        "xml": os.path.basename(xml_path),
        "block_size": block,
        "rarest_class_count_val_test": score,
        "class_order": CLASS_ORDER,
        "counts": counts,
        "train": split["train"],
        "val": split["val"],
        "test": split["test"],
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved common split -> {path}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("make", help="Build the block split from the XML.")
    m.add_argument("--xml", required=True)
    m.add_argument("--img_dir", required=True, help="Folder with the HSIE images (images missing on disk are dropped).")
    m.add_argument("--out", default="common_split.json")
    m.add_argument("--block", type=int, default=6)
    m.add_argument("--tries", type=int, default=3000)

    c = sub.add_parser("convert", help="Convert a Model-3 runs/hsie/splits.json into the common format.")
    c.add_argument("--splits", required=True)
    c.add_argument("--xml", required=True)
    c.add_argument("--out", default="common_split.json")

    s = sub.add_parser("show", help="Print class counts for an existing common split.")
    s.add_argument("--split", required=True)
    s.add_argument("--xml", required=True)

    a = ap.parse_args()

    if a.cmd == "make":
        records = load_records(a.xml, a.img_dir)
        split, score = make_block_split(records, a.block, a.tries)
        check_disjoint(split)
        counts = split_counts(records, split)
        print_counts(counts)
        print(f"Rarest class count in val/test: {score}")
        write_split(a.out, split, counts, a.xml, a.block, score, "make_block_split(seeded, identical to Model-3 run)")
    elif a.cmd == "convert":
        with open(a.splits, "r", encoding="utf-8") as f:
            old = json.load(f)
        split = {k: old[k] for k in ("train", "val", "test")}
        check_disjoint(split)
        records = load_records(a.xml)
        counts = split_counts(records, split)
        print_counts(counts)
        write_split(a.out, split, counts, a.xml, None, None, f"converted from {os.path.basename(a.splits)}")
    else:
        with open(a.split, "r", encoding="utf-8") as f:
            split = json.load(f)
        check_disjoint(split)
        print_counts(split_counts(load_records(a.xml), split))


if __name__ == "__main__":
    main()
