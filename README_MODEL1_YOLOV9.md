# Model 1: YOLOv9-C-seg baseline

Standard YOLOv9-C-seg from the official [WongKinYiu/yolov9](https://github.com/WongKinYiu/yolov9) repo (plain PyTorch, no Ultralytics package), trained and scored on the common split.

## Run in Colab
1. Open [`colab/Model1_YOLOv9_Seg_Colab.ipynb`](https://colab.research.google.com/github/Vignesvaran-K-A/iot_csdi_canopy_imaging/blob/model1-yolov9-seg/colab/Model1_YOLOv9_Seg_Colab.ipynb).
2. Runtime > Change runtime type > T4 GPU.
3. In cell 2, set `DATA` to the zip or Drive folder that holds the HSIE images.
4. Run all cells in order. After a disconnect, rerun cells 1 to 7 to resume.

Results are saved in `My Drive/canopy_model1`.

## Settings
| Setting | Value |
|---|---|
| Split | `common/common_split.json`: train 264 / val 55 / test 54 |
| Class order | leaf, flower, bud, pre_mature_pod, mature_pod, post_mature_pod (ids 1-6) |
| Input size | 1280 |
| Batch | 4, falls back to 2 if the GPU runs out of memory |
| Epochs | up to 100, early-stopping patience 20 |
| Augmentation | mosaic (off for the last 10 epochs), scale 0.5, translate 0.1, horizontal flip 0.5; no HSV, MixUp or copy-paste |
| Checkpoint selection | best validation mask mAP@50 |
| Scoring | `common/eval_harness.py --conf 0.5` |

## Changes made to the YOLOv9 repo at run time
The architecture is unchanged. Cell 3 patches:
- NumPy 2 and Pillow 10 compatibility
- validation loss, which the repo logs as 0
- division by zero in the loss for batches with no matched objects
- checkpoint selection, to follow the common protocol

## Files added
| File | Content |
|---|---|
| `common/annotations_all_days.xml` | the 373-image annotation file, copied from `feat/model3-convnext-hybrid` |
| `common/common_split.json` | output of `common/common_split.py` |
