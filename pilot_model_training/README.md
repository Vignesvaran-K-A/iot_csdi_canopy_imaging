# Pilot Model Training - Canopy Instance Segmentation

This directory contains the complete pipeline, architecture, and evaluation benchmarks for the **Mask R-CNN Instance Segmentation Pilot Model** used in the IoT Canopy Phenotyping Project.

---

## 1. Overview & Architecture

The model performs instance segmentation to detect and delineate vegetative and reproductive plant parts (leaves, flowers, buds, and pods across three maturation stages).

* **Model Framework:** PyTorch & Torchvision
* **Architecture:** Mask R-CNN (`maskrcnn_resnet50_fpn`)
* **Backbone:** ResNet-50 with Feature Pyramid Network (FPN) pre-trained on MS COCO
* **Custom Prediction Heads:**
  * `FastRCNNPredictor`: 7 target output classes (background + 6 canopy instance classes)
  * `MaskRCNNPredictor`: 256 hidden channels with transposed convolutions generating binary instance masks
* **Input Image Dimension:** $1024 \times 768 \times 3$ (HSIE-Enhanced RGB)

### Target Classes (7)
0. `__background__`
1. `leaf`
2. `flower`
3. `bud`
4. `pre_mature_pod`
5. `mature_pod`
6. `post_mature_pod`

---

## 2. Dataset Partitioning (85:15 Split)

The total dataset consists of **168 multi-week canopy images** annotated with CVAT polygons. It is partitioned using a reproducible generator seed (`seed=42`) into:
* **85% Training & Validation (142 images):** Used for neural network feature representation learning and epoch loss checkpointing.
* **15% Held-Out Test Set (26 images):** Completely unseen images reserved exclusively for post-training generalization evaluation.

### Justification: Why 85:15 (and not 70:15:15)?
1. **Sample Rarity & Small-Data Regime (168 Images):** A 70:15:15 split would leave only 117 images for training. For a 44-million parameter Mask R-CNN detector, allocating 85% (142 images) provides +21.4% more training samples, preventing feature starvation in the Region Proposal Network (RPN).
2. **Preserving Rare Phenological Classes:** Across all 168 images, there are only 52 flowers, 37 mature pods, and 3 post-mature pods. A 70% training split would under-represent rare reproductive organs, risking class collapse into background.
3. **Transfer Learning Precludes a 3rd Split:** Because the backbone is pre-trained on COCO and standard established optimization parameters are used without iterative hyperparameter grid searching, a dedicated intermediate tuning set is unnecessary.
4. **Statistical Significance of 15% Holdout:** The 26 test images contain 81 ground-truth biological instances evaluated across varying daylight and lighting conditions, offering robust statistical power for $IoU \ge 0.50$ matching.

---

## 3. Evaluation Benchmarks ($IoU \ge 0.50$, $\text{Conf} \ge 0.50$)

### A. 15% Held-Out Test Set (26 Unseen Images)
*Evaluated on completely unseen test images (never seen during training).*

| Class Name | Ground Truth (GT) | True Positives (TP) | False Positives (FP) | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **leaf** | 43 | 40 | 46 | **93.0%** | 46.5% |
| **flower** | 8 | 8 | 0 | **100.0%** | **100.0%** |
| **bud** | 21 | 21 | 6 | **100.0%** | **77.8%** |
| **pre_mature_pod** | 5 | 5 | 2 | **100.0%** | **71.4%** |
| **mature_pod** | 4 | 3 | 1 | **75.0%** | **75.0%** |
| **post_mature_pod** | 0 | 0 | 0 | 0.0% | 0.0% |

#### Test Set Confusion Matrix (Ground Truth $\to$ Predicted Class):
```text
GT \ Pred        |  Missed    leaf  flower     bud pre_mat mature_ post_ma
--------------------------------------------------------------------------
leaf             |       3      40       0       0       0       0       0
flower           |       0       0       8       0       0       0       0
bud              |       0       0       0      21       0       0       0
pre_mature_pod   |       0       0       0       0       5       0       0
mature_pod       |       0       0       0       0       1       3       0
post_mature_pod  |       0       0       0       0       0       0       0
```

---

### B. 85% Training / Validation Set (142 Images)

| Class Name | Ground Truth (GT) | True Positives (TP) | False Positives (FP) | Recall | Precision |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **leaf** | 450 | 426 | 194 | **94.7%** | 68.7% |
| **flower** | 44 | 41 | 3 | **93.2%** | **93.2%** |
| **bud** | 91 | 81 | 8 | **89.0%** | **91.0%** |
| **pre_mature_pod** | 50 | 34 | 15 | **68.0%** | **69.4%** |
| **mature_pod** | 33 | 30 | 14 | **90.9%** | **68.2%** |
| **post_mature_pod** | 3 | 0 | 0 | 0.0% | 0.0% |

#### Validation Confusion Matrix (Ground Truth $\to$ Predicted Class):
```text
GT \ Pred        |  Missed    leaf  flower     bud pre_mat mature_ post_ma
--------------------------------------------------------------------------
leaf             |      22     426       0       2       0       0       0
flower           |       1       2      41       0       0       0       0
bud              |       9       1       0      81       0       0       0
pre_mature_pod   |       5       0       1       2      34       8       0
mature_pod       |       0       0       0       0       3      30       0
post_mature_pod  |       0       0       0       0       0       3       0
```

---

## 4. Pipeline Files

| File | Description |
| :--- | :--- |
| `model.py` | Model factory constructing the Mask R-CNN ResNet-50-FPN architecture with custom heads for 7 classes. |
| `dataset.py` | PyTorch `Dataset` loading CVAT XML annotations, scaling coordinates, and converting polygons to binary raster masks (`cv2.fillPoly`). |
| `train.py` | Training loop with reproducible 85% train-val / 15% test split, SGD optimization with StepLR scheduling, and best-checkpoint saving. |
| `evaluate_model.py` | Dedicated evaluation script supporting partition selection (`--split test`, `--split train_val`, `--split all`), IoU/confidence thresholding, and confusion matrix calculation. |
| `predict.py` | Inference script with **Cross-Class NMS** ($IoU \ge 0.35$), class-adaptive thresholds, and automated selection from the 15% unseen test set. |
| `sample_dataset/` | Curated sample images across development days with matched CVAT XML annotations. |

---

## 5. Curated Sample Dataset (`sample_dataset/`)

A curated set of representative high-quality HSIE-enhanced images and matched CVAT XML annotations:

```text
sample_dataset/
├── sample_annotations.xml
└── dataset_processed/
    ├── day_02/hsie_enhanced/canopy_20260828_150037_hsie.png  (Early foliage)
    ├── day_05/hsie_enhanced/canopy_20260921_121828_hsie.png  (Flower, bud, pod & leaf)
    └── day_07/hsie_enhanced/
        ├── canopy_20260930_122535_hsie.png                  (Flower, bud & leaf)
        └── canopy_20260930_163948_hsie.png                  (Mature pods & buds)
```

---

## 6. How to Run

### A. Inference on Unseen Test Images
```bash
# Default: automatically selects test image #1 from the 15% unseen test set
python predict.py

# Select specific unseen test image by index (0 to 25)
python predict.py 0

# Run inference on any custom image path
python predict.py "sample_dataset/dataset_processed/day_05/hsie_enhanced/canopy_20260921_121828_hsie.png"
```
Output overlay with bounding boxes, segmentation masks, and confidence scores is saved to `pilot_prediction_result.png`.

### B. Evaluate the Model
```bash
# Evaluate strictly on the 15% held-out unseen test set (default)
python evaluate_model.py --split test

# Evaluate on the 85% training/validation set
python evaluate_model.py --split train_val

# Evaluate across all dataset images
python evaluate_model.py --split all
```

### C. Train the Model
```bash
# Leak-free cross-day 3-way split (Train / Val checkpointing / Locked Test)
python train.py --split-mode cross_day

# Or 70/15/15 random 3-way split
python train.py --split-mode random
```
Weights are saved as `canopy_maskrcnn.pth` alongside `canopy_maskrcnn_split_manifest.json`.

---

## 7. Independent Zero-Leakage Cross-Day Testing (`test_model.py`)

To separate testing completely from the validation split used for checkpoint selection (`Days 02, 03, 04, 05, 07, 08`), `test_model.py` evaluates `canopy_maskrcnn.pth` on **86 completely unseen annotated images (592 instances)** across **Days `01`, `05.1`, and `09`**.

```bash
# Run independent test suite with COCO Box/Mask mAP, 7x7 confusion matrices, threshold sweep, and TTA checks
python test_model.py --run-tta
```

### Key Unseen Test Results (86 Images, 592 Instances)
* **Box mAP@0.50:** `35.38%` | **Mask mAP@0.50:** `35.69%` | **Mask mAP@0.75:** `18.87%` | **Mask mAP@[0.50:0.95]:** `19.99%`
* **Raw (`conf >= 0.50`):** Micro Precision `62.7%` | Recall `42.4%` | F1 `50.6%` | Mean TP Mask IoU `80.9%`
* **Deployed (`predict.py` Adaptive Thresholds + NMS `0.35`):** Micro Precision `69.5%` (+6.8 pp) | Recall `39.2%` | F1 `50.1%` | Macro F1 `37.9%` | Mean TP Mask IoU `81.8%` | Flower–Leaf Collisions `0/1 (0.0%)`

All confusion matrices, PR curves, threshold sweeps, cross-day/scale charts, error gallery overlays, and CSV/JSON/Markdown reports are stored in [`test_results/`](test_results/TEST_REPORT.md).

---

## 8. Model 1 Upgrade — Attention-Deformable Mask R-CNN (Days 01–11)

With **Dataset 10** (`59` images, `231` polygons) and **Dataset 11** (`60` images, `152` polygons) integrated alongside Days `01–09` (**373 total annotated images, 1,727 instances**), the dataset is partitioned into a **stratified 3-way leak-free split**:
* **Train:** `259` images (gradient updates, Photometric jitter + Flip + Train-only Copy-Paste rare-class augmentation)
* **Validation:** `57` images (epoch checkpointing by highest Validation Mask mAP@0.50 & threshold calibration)
* **Locked Test:** `57` images (never seen during training, Copy-Paste bank, checkpointing, or calibration)
* **Preserved Day 06 (`processed_day06.zip`):** Evaluated via annotation-free horizontal-flip TTA consistency (`81.7%` IoU consistency).

### Architecture Upgrades (`model.py`, `augmentations.py`)
* **Deformable Conv (`DeformConv2d`) + Coordinate Attention (`CoordinateAttention`)** on FPN levels `0–3` with zero-initialized residual gates.
* **Small-organ RPN Anchor Tuning** (`16px..256px` across `0.5, 1.0, 2.0` aspect ratios).
* **Class-Balanced Focal Loss** (`gamma=1.5`) weighted from Train split frequencies.

### Separate Validation vs. Locked Test Benchmarks (`46.54M` params, `4.04–4.89 FPS`)
| Split | Box mAP@0.50 | Mask mAP@0.50 | Mask mAP@0.75 | Mask mAP@[0.50:0.95] | Deployed Micro P / R / F1 | Macro F1 | Mean TP Mask IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Validation (57 imgs)** | 69.80% | 69.47% | 55.70% | 50.28% | 68.5% / 63.4% / 65.9% | 69.4% | 84.9% |
| **Locked Test (57 imgs)** | **57.40%** | **57.08%** | **48.19%** | **41.75%** | **60.2% / 60.7% / 60.4%** | **54.8%** | **86.8%** |

* Validation reports & confusion matrices: [`val_results_model1/`](val_results_model1/TEST_REPORT.md)
* Locked Test reports & confusion matrices: [`test_results_model1/`](test_results_model1/TEST_REPORT.md)
* Training curves: [`canopy_model1_attn_deform_maskrcnn_training_curves.png`](canopy_model1_attn_deform_maskrcnn_training_curves.png)
