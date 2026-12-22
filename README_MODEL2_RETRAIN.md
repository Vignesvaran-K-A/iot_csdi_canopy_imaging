# Model 2 retraining on the common split

Model 2 = Attention-Deformable Mask R-CNN (the previous "Model 1"). The architecture is unchanged.
It is retrained so it can be compared fairly with Model 1 (YOLO baseline) and Model 3 (CanopySeg-Net).

## Why retrain
The old checkpoint was trained on a stratified random split. The comparison uses a block split,
so some of its test images were in the old model's training data. Re-testing the old weights would leak data.

## Common protocol (applies to all three models)
| Setting | Value |
|---|---|
| Annotations | `annotations_all_days.xml` (373 images) + `images_hsie/` |
| Split | `common_split.json`: block split, train 264 / val 55 / test 54 |
| Class order | leaf, flower, bud, pre_mature_pod, mature_pod, post_mature_pod (ids 1-6) |
| Input size | 1280 x 960 |
| Epochs | 40 |
| Checkpoint selection | best validation mask mAP@50 (test set never used) |
| Scoring | `common/eval_harness.py` on COCO-JSON predictions at original resolution |

## Files in this patch
| File | Status | What it does |
|---|---|---|
| `common/common_split.py` | new | Builds the frozen block split (identical to the Model 3 run) |
| `common/eval_harness.py` | new | Scores any model's predictions: the 12 metrics + confusion matrix |
| `pilot_model_training/dataset.py` | changed | `image_dir=` stem lookup, `indices_for_names()` |
| `pilot_model_training/model.py` | changed | `configure_input_size()` stops torchvision rescaling to 800 px |
| `pilot_model_training/train.py` | changed | `--xml --img-dir --split-json --target-size --out-dir --resume`, loss components, 40 epochs |
| `pilot_model_training/test_model.py` | changed | Reads image dir and input size from the manifest |
| `pilot_model_training/export_coco_predictions.py` | new | COCO-JSON predictions + params/GFLOPs/latency |
| `colab/Model2_Retrain_Common_Split_Colab.ipynb` | new | End-to-end Colab run |

## Put the patch on a new branch
```bash
git fetch origin
git checkout -b feat/model2-common-split origin/feat/independent-test-evaluation
# unzip model2_retrain_patch.zip in the repo root (overwrites the 4 changed files, adds the new ones)
git add common pilot_model_training colab README_MODEL2_RETRAIN.md
git commit -m "feat(model2): retrain on common block split, shared eval harness, resume support"
git push -u origin feat/model2-common-split
```

## Run in Colab
1. Open `colab/Model2_Retrain_Common_Split_Colab.ipynb` in Colab (GitHub tab, branch `feat/model2-common-split`).
2. Runtime > Change runtime type > T4 GPU.
3. Run cells 1 to 12 in order. After a disconnect, set `RESUME = True` and run cell 6 again.

## Command-line equivalents
```bash
python common/common_split.py make --xml annotations_all_days.xml --img_dir images_hsie --out common_split.json
cd pilot_model_training
python train.py --xml ../annotations_all_days.xml --img-dir ../images_hsie --split-json ../common_split.json \
    --target-size 1280 960 --epochs 40 --batch-size 2 --grad-accum 2 --seed 42 --out-dir runs/model2_seed42
python test_model.py --arch attn_deform_maskrcnn --weights runs/model2_seed42/canopy_model2_attn_deform_maskrcnn.pth \
    --manifest runs/model2_seed42/canopy_model2_attn_deform_maskrcnn_split_manifest.json \
    --calibration runs/model2_seed42/canopy_model2_attn_deform_maskrcnn_calibration.json --out-dir runs/model2_seed42/test_results
python export_coco_predictions.py --weights runs/model2_seed42/canopy_model2_attn_deform_maskrcnn.pth \
    --manifest runs/model2_seed42/canopy_model2_attn_deform_maskrcnn_split_manifest.json --split test \
    --out runs/model2_seed42/predictions_test.json
python ../common/eval_harness.py --xml ../annotations_all_days.xml --split ../common_split.json --subset test \
    --pred runs/model2_seed42/predictions_test.json --model_name "Model 2" --out runs/model2_seed42/eval_raw \
    --history runs/model2_seed42/canopy_model2_attn_deform_maskrcnn_training_history.json \
    --speed_json runs/model2_seed42/predictions_test_speed.json
```

## Outputs (in the run folder)
| File | Content |
|---|---|
| `canopy_model2_attn_deform_maskrcnn.pth` | best checkpoint (by validation mask mAP@50) |
| `*_last.pt` | full training state for `--resume` |
| `*_training_history.json`, `*_training_curves.png` | train/val loss (total + components), val mAP per epoch |
| `*_calibration.json` | per-class confidence thresholds tuned on validation |
| `test_results/` | detailed report: raw + deployed confusion matrices, cross-day, error gallery |
| `eval_raw/`, `eval_deployed/` | harness: `REPORT.md`, `metrics.json`, `per_class_metrics.csv`, confusion matrices, loss curves |

## Notes
- If you get CUDA out-of-memory, use `--batch-size 1 --grad-accum 4` (same effective batch).
- For the final comparison, repeat with `--seed 7` and `--seed 2026` and report mean +/- std.
- Use the `eval_raw` numbers (score >= 0.50) when comparing with the other models. `eval_deployed` shows the calibrated dashboard setting.
