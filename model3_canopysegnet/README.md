# Model 3: CanopySeg-Net

Instance segmentation of okra canopy images. The model outlines six organs: leaf, flower, bud, pre-mature pod, mature pod and post-mature pod. Its input is an HSIE image (hue, saturation, and Depth Anything V2 depth in place of intensity).

## Final results on the common split

Model 3 was retrained on the common split (264 training, 55 validation, 54 test
images, seed 42), the same split as Models 1 and 2. Training stopped early at
epoch 69 and the best epoch was 49. All three models were scored with
common/eval_harness.py from the dl_model2 branch. Use these numbers for the
comparison.

| Metric (54 test images) | Model 1 | Model 2 | Model 3 |
|---|---|---|---|
| Mask mAP@50 (%) | 57.80 | 57.90 | 45.85 |
| Mask mAP@50:95 (%) | 41.18 | 41.62 | 29.05 |
| Mask precision (%) | 57.81 | 61.27 | 57.14 |
| Mask recall (%) | 53.88 | 60.68 | 56.31 |
| Mask F1 (%) | 55.78 | 60.98 | 56.72 |
| Dice (%) | 89.75 | 90.53 | 87.87 |
| CSDI RMSE (points) | 1.20 | 1.22 | 1.81 |
| CSDI R2 | 0.86 | 0.87 | 0.73 |

Model 2 was selected as the final model. The files are in
results/canopysegnet_F_common_split.

## First run (older split)

These results come from the first full training run (26-27 December 2026, seed 42). That run used its own split: 269 training, 48 validation and 56 test images, listed in `results/test_images.txt`.

Models 1 and 2 use `common/common_split.json` (264 / 55 / 54). Only 12 images are in both test sets, so the numbers below must not be compared directly with Model 1 or Model 2. That comparison needs Model 3 trained on the common split.

## Results on the test images

56 images with 259 labelled organs. The confidence (0.60) was chosen on the validation images. Organs are matched at mask IoU 0.5 or higher.

| Metric | CanopySeg-Net F |
|---|---|
| Mask mAP@50 | 0.556 |
| Mask mAP@50:95 | 0.365 |
| Precision / recall / F1 | 0.553 / 0.602 / 0.577 |
| Dice (correctly matched organs) | 0.887 |
| Parameters | 19.8 M |
| Model size | 79.6 MB |
| Inference on a Kaggle T4 (1280 x 960) | about 180 ms per image |

| Class | Labelled | Precision | Recall | F1 | Dice | AP@50 |
|---|---|---|---|---|---|---|
| Leaf | 113 | 0.526 | 0.628 | 0.573 | 0.900 | 0.548 |
| Flower | 17 | 0.909 | 0.588 | 0.714 | 0.950 | 0.714 |
| Bud | 67 | 0.522 | 0.701 | 0.599 | 0.844 | 0.569 |
| Pre-mature pod | 31 | 0.773 | 0.548 | 0.642 | 0.893 | 0.635 |
| Mature pod | 22 | 0.450 | 0.409 | 0.429 | 0.915 | 0.518 |
| Post-mature pod | 9 | 0.500 | 0.222 | 0.308 | 0.912 | 0.351 |

![Confusion matrix](results/canopysegnet_F/confusion_matrix.png)

`results/comparison.md` compares all models and is rebuilt each time `evaluate.py` runs.

## Ablation (validation images, one seed)

| Version | Adds | Mask mAP@50 | Mask mAP@50:95 | Box mAP@50 |
|---|---|---|---|---|
| A | RegNetY, FPN, FCOS head, CondInst masks | 0.593 | 0.399 | 0.574 |
| B | BiFPN with P2 | 0.585 | 0.400 | 0.583 |
| C | DCNv2 and coordinate attention | 0.581 | 0.390 | 0.569 |
| D | Self-attention on P5 | 0.582 | 0.390 | 0.566 |
| E | Ordinal pod stage | 0.559 | 0.378 | 0.536 |
| F | Task-aligned assignment (full model) | 0.576 | 0.379 | 0.535 |

The added parts did not improve on version A in this run. The mask differences are small, and each version was trained once.

## Use

    pip install -r requirements.txt

Download `best.pt` from the release `model3-v1.0` and put it beside `app.py`.

- Web page on your own computer: `python app.py`
- Web page on Colab: open `notebooks/Canopy_Web_App.ipynb`
- Recalculate all test results from the model: open `notebooks/Canopy_Test_Results.ipynb` (needs the dataset)

## Score another model

Use the images in `results/test_images.txt`. None of them may have been used to train that model. Save its predictions as a COCO results file (the format is described at the top of `evaluate.py`), then run:

    python evaluate.py --name "YOLO" --out results/yolo --pred yolo_test.json --conf 0.50 --params-m 0 --size-mb 0 --ms 0

Replace the example numbers with that model's own. Choose `--conf` on the validation images, and measure `--ms` on the same type of GPU for every model.

## Limits

- Post-mature pods are the weakest class. There were 46 in training and 9 in the test images.
- The model was trained on HSIE images only. `app.py` converts raw photos with the same steps as `canopy_dl_testing_portal/backend/hsie.py`. Accuracy on raw photos has not been measured.
- Some visible leaves have no label in the test images, so correct detections of them are counted as false. In `canopy_20260902_115614_hsie.png`, 5 leaves are labelled and the model found 13.
- CSDI was measured only for the retrained model.
