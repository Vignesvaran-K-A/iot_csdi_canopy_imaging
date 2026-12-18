# Independent Test Evaluation Report (attn_deform_maskrcnn)

- **Evaluated Checkpoint:** `canopy_model1_attn_deform_maskrcnn.pth` (`46.54M` params, `178.1 MB`, `4.04 FPS` / `247.4 ms/img`)
- **Test Partition:** Manifest 'TEST' split (stratified, seed=42) (**57 images**, **239 instances**)

## 1. Aggregate COCO & Instance Metrics
- **Box mAP@0.50:** 57.40%
- **Mask mAP@0.50:** 57.08%
- **Mask mAP@0.75:** 48.19%
- **Mask mAP@[0.50:0.95]:** 41.75%

| Mode | Micro P | Micro R | Micro F1 | Macro F1 | Weighted F1 | Mean TP Mask IoU | Flower-Leaf Collision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw (conf>=0.50) | 53.4% | 62.8% | 57.7% | 51.4% | 57.7% | 86.5% | 0/9 (0.0%) |
| Deployed (Adaptive + NMS) | 60.2% | 60.7% | 60.4% | 54.8% | 59.9% | 86.8% | 0/9 (0.0%) |

## 2. Per-Class Performance (Deployed Pipeline: Adaptive Thresholds + NMS 0.35)
| Class | GT | TP | FP | FN | Precision | Recall | F1 | Mask IoU | Mask AP@0.50 | Test F1-Opt Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **leaf** | 115 | 83 | 49 | 32 | 62.9% | 72.2% | 67.2% | 89.9% | 69.1% | 0.65 |
| **flower** | 11 | 7 | 2 | 4 | 77.8% | 63.6% | 70.0% | 93.6% | 84.5% | 0.40 |
| **bud** | 50 | 28 | 19 | 22 | 59.6% | 56.0% | 57.7% | 79.1% | 60.0% | 0.55 |
| **pre_mature_pod** | 25 | 12 | 10 | 13 | 54.5% | 48.0% | 51.1% | 79.3% | 47.0% | 0.65 |
| **mature_pod** | 28 | 12 | 13 | 16 | 48.0% | 42.9% | 45.3% | 87.1% | 49.3% | 0.60 |
| **post_mature_pod** | 10 | 3 | 3 | 7 | 50.0% | 30.0% | 37.5% | 87.3% | 32.6% | 0.65 |

## 3. Cross-Day Generalization (Deployed Pipeline)
| Day | Images | GT | TP | FP | FN | Precision | Recall | F1 | Mean Mask IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| day_01 | 2 | 3 | 3 | 1 | 0 | 75.0% | 100.0% | 85.7% | 96.5% |
| day_02 | 3 | 13 | 13 | 0 | 0 | 100.0% | 100.0% | 100.0% | 94.2% |
| day_03 | 3 | 15 | 14 | 11 | 1 | 56.0% | 93.3% | 70.0% | 94.8% |
| day_04 | 5 | 25 | 17 | 11 | 8 | 60.7% | 68.0% | 64.2% | 87.0% |
| day_05 | 4 | 19 | 12 | 8 | 7 | 60.0% | 63.2% | 61.5% | 86.0% |
| day_05.1 | 7 | 55 | 31 | 5 | 24 | 86.1% | 56.4% | 68.1% | 81.9% |
| day_07 | 8 | 25 | 14 | 18 | 11 | 43.8% | 56.0% | 49.1% | 89.7% |
| day_08 | 2 | 8 | 4 | 5 | 4 | 44.4% | 50.0% | 47.1% | 90.3% |
| day_09 | 6 | 35 | 20 | 9 | 15 | 69.0% | 57.1% | 62.5% | 83.0% |
| day_10 | 10 | 28 | 9 | 22 | 19 | 29.0% | 32.1% | 30.5% | 80.6% |
| day_11 | 7 | 13 | 8 | 6 | 5 | 57.1% | 61.5% | 59.3% | 86.9% |

## 4. Unannotated Days TTA Flip-Consistency Stress Test
| Day Archive | Sampled | Mean Detections/Img | Mean Confidence | TTA Flip IoU Consistency |
| :--- | :---: | :---: | :---: | :---: |
| processed_day06 | 8 | 3.88 | 76.2% | 81.7% |
