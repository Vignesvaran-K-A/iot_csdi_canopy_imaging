# Independent Test Evaluation Report (attn_deform_maskrcnn)

- **Evaluated Checkpoint:** `canopy_model2_attn_deform_maskrcnn.pth` (`46.54M` params, `178.1 MB`, `4.31 FPS` / `232.3 ms/img`)
- **Test Partition:** Manifest 'TEST' split (common_block, seed=42) (**54 images**, **206 instances**)

## 1. Aggregate COCO & Instance Metrics
- **Box mAP@0.50:** 57.25%
- **Mask mAP@0.50:** 57.66%
- **Mask mAP@0.75:** 45.31%
- **Mask mAP@[0.50:0.95]:** 41.83%

| Mode | Micro P | Micro R | Micro F1 | Macro F1 | Weighted F1 | Mean TP Mask IoU | Flower-Leaf Collision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw (conf>=0.50) | 57.1% | 64.6% | 60.6% | 58.0% | 60.9% | 83.2% | 0/11 (0.0%) |
| Deployed (Adaptive + NMS) | 61.9% | 60.7% | 61.3% | 57.3% | 60.9% | 83.4% | 0/11 (0.0%) |

## 2. Per-Class Performance (Deployed Pipeline: Adaptive Thresholds + NMS 0.35)
| Class | GT | TP | FP | FN | Precision | Recall | F1 | Mask IoU | Mask AP@0.50 | Test F1-Opt Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **leaf** | 35 | 22 | 27 | 13 | 44.9% | 62.9% | 52.4% | 91.3% | 48.1% | 0.70 |
| **flower** | 15 | 10 | 2 | 5 | 83.3% | 66.7% | 74.1% | 93.5% | 74.0% | 0.40 |
| **bud** | 77 | 55 | 26 | 22 | 67.9% | 71.4% | 69.6% | 75.9% | 68.6% | 0.60 |
| **pre_mature_pod** | 34 | 24 | 5 | 10 | 82.8% | 70.6% | 76.2% | 85.3% | 83.0% | 0.55 |
| **mature_pod** | 28 | 10 | 14 | 18 | 41.7% | 35.7% | 38.5% | 89.8% | 24.9% | 0.55 |
| **post_mature_pod** | 17 | 4 | 3 | 13 | 57.1% | 23.5% | 33.3% | 89.9% | 47.3% | 0.50 |

## 3. Cross-Day Generalization (Deployed Pipeline)
| Day | Images | GT | TP | FP | FN | Precision | Recall | F1 | Mean Mask IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| unknown_day | 54 | 206 | 125 | 77 | 81 | 61.9% | 60.7% | 61.3% | 83.4% |
