# Evaluation report: Model 2 Attn-Deform Mask R-CNN

- Split: `common_split.json` / **test** (54 images, 206 GT instances)
- Matching: IoU >= 0.5, score >= 0.5
- mAP: pycocotools COCOeval at original image resolution

- Params: 46.54 M | GFLOPs: 571.4 | Latency: 341.9 ms | FPS: 2.92 | Device: Tesla T4

## Key metrics

| # | Metric | Value |
| :-: | :-- | :-: |
| 1 | Training loss (final epoch) | 0.1387 |
| 2 | Validation loss (final / min) | 0.5307 / 0.4820 |
| 3 | Box Precision | 57.08% |
| 4 | Box Recall | 64.56% |
| 5 | Box mAP@50 | 57.77% |
| 6 | Box mAP@50:95 | 40.33% |
| 7 | Mask Precision | 57.08% |
| 8 | Mask Recall | 64.56% |
| 9 | Mask mAP@50 | 57.90% |
| 10 | Mask mAP@50:95 | 41.62% |
| 11 | Dice (mean over TP masks) | 90.42% |
| 12 | F1 (mask) micro / macro | 60.59% / 57.97% |

Extra: mean TP mask IoU 83.06% | Box F1 micro 60.59% | ghost FPs 78 | missed 51 | mean count MAE/img 0.43 | Mask AP small/medium/large -100.00% / 7.57% / 41.78%

## Per-class (mask matching)

| Class | GT | TP | FP | FN | Precision | Recall | F1 | Dice | Mask AP50 | Mask AP50:95 | Box AP50 | Count MAE |
| :-- | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: | :-: |
| leaf | 35 | 27 | 43 | 8 | 38.57% | 77.14% | 51.43% | 94.21% | 48.19% | 39.17% | 48.68% | 0.76 |
| flower | 15 | 10 | 2 | 5 | 83.33% | 66.67% | 74.07% | 96.54% | 73.98% | 64.24% | 73.98% | 0.13 |
| bud | 77 | 57 | 31 | 20 | 64.77% | 74.03% | 69.09% | 85.94% | 68.62% | 33.78% | 70.72% | 0.69 |
| pre_mature_pod | 34 | 24 | 5 | 10 | 82.76% | 70.59% | 76.19% | 91.64% | 82.99% | 58.23% | 82.99% | 0.28 |
| mature_pod | 28 | 10 | 16 | 18 | 38.46% | 35.71% | 37.04% | 94.35% | 26.29% | 19.13% | 26.02% | 0.44 |
| post_mature_pod | 17 | 5 | 3 | 12 | 62.50% | 29.41% | 40.00% | 94.98% | 47.35% | 35.20% | 44.24% | 0.28 |

## Confusion matrix (mask matching)

![counts](confusion_matrix_counts.png)

![normalized](confusion_matrix_normalized.png)

## Loss curves

![loss](loss_curves.png)
