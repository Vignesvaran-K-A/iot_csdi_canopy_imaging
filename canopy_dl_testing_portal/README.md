# Canopy DL Testing Studio (`canopy_dl_testing_portal/`)

Dedicated web interface for **real-time Deep Learning inference and visual testing** of Canopy Instance Segmentation models (separate from `automated_image_processing_pipeline/`).

## Features
* **Model Switcher:** Test **Model 1 (`Attention-Deformable Mask R-CNN`)** or **Baseline (`Mask R-CNN ResNet-50-FPN`)** live.
* **Auto HSIE Preprocessing:** Raw field RGB uploads (`.jpg`, `.png`, `.webp`, webcam captures) are automatically converted through **Depth Anything V2 + RGB-to-HSI + HSIE fusion** before segmentation (or toggle **Already HSIE-enhanced** for `*_hsie.png` inputs).
* **Live Diagnostics:** 6-class organ counts (`leaf`, `flower`, `bud`, `pre_mature_pod`, `mature_pod`, `post_mature_pod`), confidence scores, bounding boxes, latency breakdown (`HSIE ms` + `Model ms`), zoom modal, and prediction history.

## Quick Start
```bash
cd canopy_dl_testing_portal
python run_portal.py
```
Or double-click `start.bat` on Windows (runs on **`http://127.0.0.1:8001`** so it can run alongside `automated_image_processing_pipeline` on `:8000`).
