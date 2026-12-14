# Independent Test Evaluation Report (Zero-Leakage Unseen Days)

- **Evaluated Checkpoint:** `canopy_maskrcnn.pth` (as-is, trained on Days 02, 03, 04, 05, 07, 08)
- **Independent Unseen Test Set:** Days `01`, `05.1`, `09` (**86 images**, **592 instances**)

## 1. Aggregate COCO & Instance Metrics
- **Box mAP@0.50:** 35.38%
- **Mask mAP@0.50:** 35.69%
- **Mask mAP@0.75:** 18.87%
- **Mask mAP@[0.50:0.95]:** 19.99%

| Mode | Micro P | Micro R | Micro F1 | Macro F1 | Weighted F1 | Mean TP Mask IoU | Flower-Leaf Collision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw (conf>=0.50) | 62.7% | 42.4% | 50.6% | 37.2% | 50.6% | 80.9% | 0/1 (0.0%) |
| Deployed (Adaptive + NMS) | 69.5% | 39.2% | 50.1% | 37.9% | 49.9% | 81.8% | 0/1 (0.0%) |

## 2. Per-Class Performance (Deployed Pipeline: Adaptive Thresholds + NMS 0.35)
| Class | GT | TP | FP | FN | Precision | Recall | F1 | Mask IoU | Mask AP@0.50 | Optimal Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **leaf** | 330 | 119 | 49 | 211 | 70.8% | 36.1% | 47.8% | 86.1% | 43.3% | 0.50 |
| **flower** | 7 | 1 | 0 | 6 | 100.0% | 14.3% | 25.0% | 73.1% | 24.5% | 0.50 |
| **bud** | 158 | 72 | 24 | 86 | 75.0% | 45.6% | 56.7% | 75.6% | 53.8% | 0.40 |
| **pre_mature_pod** | 52 | 21 | 18 | 31 | 53.8% | 40.4% | 46.2% | 78.9% | 48.0% | 0.55 |
| **mature_pod** | 43 | 19 | 11 | 24 | 63.3% | 44.2% | 52.1% | 81.6% | 44.5% | 0.50 |
| **post_mature_pod** | 2 | 0 | 0 | 2 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.25 |

## 3. Cross-Day Generalization (Deployed Pipeline)
| Day | Images | GT | TP | FP | FN | Precision | Recall | F1 | Mean Mask IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| day_01 | 11 | 36 | 19 | 8 | 17 | 70.4% | 52.8% | 60.3% | 91.9% |
| day_05.1 | 45 | 288 | 136 | 47 | 152 | 74.3% | 47.2% | 57.7% | 82.4% |
| day_09 | 30 | 268 | 77 | 47 | 191 | 62.1% | 28.7% | 39.3% | 78.1% |

## 4. Unannotated Days TTA Flip-Consistency Stress Test
| Day Archive | Sampled | Mean Detections/Img | Mean Confidence | TTA Flip IoU Consistency |
| :--- | :---: | :---: | :---: | :---: |
| processed_day_10 | 5 | 3.40 | 81.0% | 78.5% |
| processed_day_11 | 5 | 2.00 | 69.5% | 71.1% |
| processed_day06 | 5 | 4.20 | 77.3% | 52.4% |
