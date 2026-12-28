# CSDI with the final model (Model 2)

Crop shoot density index from the saved test predictions of Model 2, Attention-Deformable Mask R-CNN.

    CSDI (%) = 100 x pixels of buds, flowers and pods / pixels of the whole image

It follows the tea shoot density index of Chen et al. (2026), Computers and Electronics in Agriculture 241, 111251, Eq. 1. Leaf is left out because the paper excludes mature leaves.

## Run

```bash
pip install -r csdi/requirements.txt
python csdi/csdi.py
```

No GPU or images are needed. Tables and graphs are saved in `csdi/results`.

## Result on the 54 common test images

| Measure | Value |
|---|---|
| Mean CSDI, hand labels | 4.42% |
| Mean CSDI, Model 2 | 4.40% |
| RMSE | 1.22 points |
| MAE | 0.72 points |
| R2 | 0.87 |
| Slope | 1.00 |

![CSDI from Model 2 against hand labels](results/1_csdi_scatter.png)

## Why Model 2

All three models were scored on the same 54 test images with `common/eval_harness.py`. Model 3 was retrained on the common split first.

| Metric | Model 1, YOLOv9-C-seg | Model 2, Attention-Deformable Mask R-CNN | Model 3, CanopySeg-Net |
|---|---|---|---|
| CSDI RMSE (points) | 1.20 | 1.22 | 1.81 |
| CSDI R2 | 0.86 | 0.87 | 0.73 |
| Mask mAP@50 (%) | 57.80 | 57.90 | 45.85 |
| Mask mAP@50:95 (%) | 41.18 | 41.62 | 29.05 |
| Mask F1 (%) | 55.78 | 60.98 | 56.72 |

Rule: lowest CSDI RMSE, then mask mAP@50:95 when the RMSE values are too close to call. The RMSE differences were too close to call (95% bootstrap range includes 0), so Model 2 was selected by mask mAP@50:95. Models 1 and 2 are practically tied. The rule was set before Model 1's CSDI error and the retrained Model 3's results were known.

## Limits

- The paper divides by canopy pixels. The whole image is used here because the images have no canopy mask.
- Camera distance and angle changed between photos, so CSDI by date is not a growth curve.
- Late pod stages are often confused with each other. Use the total CSDI, not CSDI for each pod stage.
- Many leaves in the 28 and 30 October images are not labelled, so leaf scores are unreliable. Leaf is not part of CSDI.
