# Model 3 — Hybrid CNN–Transformer Pyramid Segmentor (`ConvNeXt-Tiny + GlobalBlock + DualScaleMaskHead`)

Standalone training, Colab execution, and confusion-matrix evaluation suite for **Model 3** (`D:\canopy_model3_hybrid` / `model3_convnext_hybrid/`), integrated with **Canopy DL Testing Studio** (`canopy_dl_testing_portal/`).

## Architecture Overview
- **Backbone:** `ConvNeXt-Tiny` (`IMAGENET1K_V1`) multi-scale CNN stem (`C2..C5`)
- **Global Context:** `GlobalBlock` (2 Transformer encoder layers with 2D sinusoidal positional encoding on `C5` + zero-init residual gate) + `FPN` (`256` channels)
- **Dual-Scale Mask Head:** `28×28` RoIAlign with parallel fine (`28×28`) + coarse dilated (`14×14`) branches, upsampled to `56×56` masks
- **Sampling & Anchors:** Repeat-Factor Sampling (`t=0.3`), small-organ RPN anchors (`16px..256px`), scale jitter (`640..896`)

## Locked Test Set Summary (`54` Test Images, `206` GT Instances)
- **Mask mAP@0.50:** `53.20%` (`mAP@[0.50:0.95]: 37.70%`)
- **Macro-F1 (`Conf >= 0.50`):** `59.8%` | **Micro-F1:** `63.5%` | **Mean TP Mask IoU:** `84.73%`
- **Inference Speed (Tesla T4):** `340.9 ms` (`~2.93 FPS`), `50.40M` params (`192.3 MB`)
- **Strongest Gains:** `pre_mature_pod` AP50 = **`75.3%`** (`79.4%` CM recall), `bud` CM recall = **`67.5%`**

## Colab Usage
1. Package `train.py`, `eval_confusion_matrix.py`, `annotations_all_days.xml`, and `images_hsie/` into `model3_workspace_colab.zip`.
2. Open `Canopy_Model3_ConvNeXt_Colab.ipynb` on a Google Colab **T4 GPU** runtime and run Cells 1–6:
   - `python train.py split --xml annotations_all_days.xml --img_dir images_hsie --out runs/hsie`
   - `python train.py train --xml annotations_all_days.xml --img_dir images_hsie --out runs/hsie --epochs 40 --bs 2 --max_side 1280 --eval_every 5`
   - `python train.py test --xml annotations_all_days.xml --img_dir images_hsie --out runs/hsie --max_side 1280`
   - `python eval_confusion_matrix.py --xml annotations_all_days.xml --img_dir images_hsie --run_dir runs/hsie --split test --max_side 1280`
3. Note: Class order inside `train.py` is `1=leaf, 2=bud, 3=flower, ...`, which `canopy_dl_testing_portal/backend/segmenter.py` automatically remaps `{2 ↔ 3}` to match Model 1 & Baseline (`2=flower, 3=bud`).
