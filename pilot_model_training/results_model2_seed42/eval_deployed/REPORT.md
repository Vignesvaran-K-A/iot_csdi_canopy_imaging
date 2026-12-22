# Evaluation report: Model 2 (deployed)

- Split: `common_split.json` / **test** (54 images, 206 GT instances)
- Matching: IoU >= 0.5, score >= 0.5 (per-class thresholds from --class_conf)
- mAP: pycocotools COCOeval at original image resolution

- Params: 46.54 M | GFLOPs: 571.4 | Latency: 341.9 ms | FPS: 2.92 | Device: Tesla T4

## Key metrics

| # | Metric | Value |
| :-: | :-- | :-: |
| 1 | Training loss (final epoch) | 0.1387 |
| 2 | Validation loss (final / min) | 0.5307 / 0.4820 |
| 3 | Box Precision | 61.27% |
| 4 | Box Recall | 60.68% |
| 5 | Box mAP@50 | 57.77% |
| 6 | Box mAP@50:95 | 40.33% |
| 7 | Mask Precision | 61.27% |
| 8 | Mask Recall | 60.68% |
| 9 | Mask mAP@50 | 57.90% |
| 10 | Mask mAP@50:95 | 41.62% |
| 11 | Dice (mean over TP masks) | 90.53% |
| 12 | F1 (mask) micro / macro | 60.98% / 57.11% |

Extra: mean TP mask IoU 83.24% | Box F1 micro 60.98% | ghost FPs 58 | missed 60 | mean count MAE/img 0.38 | Mask AP small/medium/large -100.00% / 7.57% / 41.78%

## Per-class (mask matching)

| Class | GT | TP | FP | FN | Precision | Recall | F1 | Dice | Mask AP50 | Mask AP50:95 | Box AP50 | Count MAE |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| leaf | 35 | 22 | 27 | 13 | 44.90% | 62.86% | 52.38% | 95.28% | 48.19% | 39.17% | 48.68% | 0.48 |
| flower | 15 | 10 | 2 | 5 | 83.33% | 66.67% | 74.07% | 96.54% | 73.98% | 64.24% | 73.98% | 0.13 |
| bud | 77 | 55 | 26 | 22 | 67.90% | 71.43% | 69.62% | 86.05% | 68.62% | 33.78% | 70.72% | 0.63 |
| pre_mature_pod | 34 | 24 | 5 | 10 | 82.76% | 70.59% | 76.19% | 91.64% | 82.99% | 58.23% | 82.99% | 0.28 |
| mature_pod | 28 | 10 | 16 | 18 | 38.46% | 35.71% | 37.04% | 94.35% | 26.29% | 19.13% | 26.02% | 0.44 |
| post_mature_pod | 17 | 4 | 3 | 13 | 57.14% | 23.53% | 33.33% | 94.76% | 47.35% | 35.20% | 44.24% | 0.30 |

## Confusion matrix (mask matching)

![counts](confusion_matrix_counts.png)

![normalized](confusion_matrix_normalized.png)

## Loss curves

![loss](loss_curves.png)
