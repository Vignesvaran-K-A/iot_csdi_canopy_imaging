# Independent Test Evaluation Report (attn_deform_maskrcnn)

- **Evaluated Checkpoint:** `canopy_model1_attn_deform_maskrcnn.pth` (`46.54M` params, `178.1 MB`, `4.89 FPS` / `204.3 ms/img`)
- **Test Partition:** Manifest 'VAL' split (stratified, seed=42) (**57 images**, **268 instances**)

## 1. Aggregate COCO & Instance Metrics
- **Box mAP@0.50:** 69.80%
- **Mask mAP@0.50:** 69.47%
- **Mask mAP@0.75:** 55.70%
- **Mask mAP@[0.50:0.95]:** 50.28%

| Mode | Micro P | Micro R | Micro F1 | Macro F1 | Weighted F1 | Mean TP Mask IoU | Flower-Leaf Collision |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw (conf>=0.50) | 61.5% | 66.0% | 63.7% | 66.5% | 64.1% | 84.7% | 1/11 (9.1%) |
| Deployed (Adaptive + NMS) | 68.5% | 63.4% | 65.9% | 69.4% | 66.0% | 84.9% | 0/11 (0.0%) |

## 2. Per-Class Performance (Deployed Pipeline: Adaptive Thresholds + NMS 0.35)
| Class | GT | TP | FP | FN | Precision | Recall | F1 | Mask IoU | Mask AP@0.50 | Test F1-Opt Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **leaf** | 133 | 82 | 44 | 51 | 65.1% | 61.7% | 63.3% | 87.6% | 64.2% | 0.55 |
| **flower** | 14 | 11 | 0 | 3 | 100.0% | 78.6% | 88.0% | 92.8% | 84.6% | 0.50 |
| **bud** | 56 | 40 | 15 | 16 | 72.7% | 71.4% | 72.1% | 75.7% | 76.5% | 0.65 |
| **pre_mature_pod** | 28 | 17 | 7 | 11 | 70.8% | 60.7% | 65.4% | 84.7% | 67.3% | 0.50 |
| **mature_pod** | 28 | 14 | 11 | 14 | 56.0% | 50.0% | 52.8% | 88.3% | 42.8% | 0.60 |
| **post_mature_pod** | 9 | 6 | 1 | 3 | 85.7% | 66.7% | 75.0% | 89.2% | 81.4% | 0.65 |

## 3. Cross-Day Generalization (Deployed Pipeline)
| Day | Images | GT | TP | FP | FN | Precision | Recall | F1 | Mean Mask IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| day_01 | 2 | 2 | 1 | 0 | 1 | 100.0% | 50.0% | 66.7% | 65.8% |
| day_02 | 3 | 31 | 24 | 2 | 7 | 92.3% | 77.4% | 84.2% | 90.8% |
| day_03 | 3 | 10 | 9 | 4 | 1 | 69.2% | 90.0% | 78.3% | 94.8% |
| day_04 | 5 | 14 | 10 | 13 | 4 | 43.5% | 71.4% | 54.1% | 87.9% |
| day_05 | 4 | 24 | 15 | 4 | 9 | 78.9% | 62.5% | 69.8% | 90.1% |
| day_05.1 | 6 | 40 | 28 | 8 | 12 | 77.8% | 70.0% | 73.7% | 78.8% |
| day_07 | 7 | 30 | 22 | 11 | 8 | 66.7% | 73.3% | 69.8% | 87.4% |
| day_08 | 3 | 8 | 7 | 0 | 1 | 100.0% | 87.5% | 93.3% | 82.5% |
| day_09 | 5 | 53 | 15 | 10 | 38 | 60.0% | 28.3% | 38.5% | 77.7% |
| day_10 | 9 | 32 | 22 | 15 | 10 | 59.5% | 68.8% | 63.8% | 84.4% |
| day_11 | 10 | 24 | 17 | 11 | 7 | 60.7% | 70.8% | 65.4% | 81.5% |
