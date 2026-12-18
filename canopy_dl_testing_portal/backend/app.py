import json
import uuid
import time
import logging
from pathlib import Path
from typing import Dict, Any, Optional

import cv2
import numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from .config import BASE_DIR, REALTIME_DIR, ALLOWED_EXTENSIONS, MAX_IMAGE_UPLOAD_BYTES, MODEL_SPECS
from .hsie import generate_hsie_outputs, check_plant_canopy_presence
from .segmenter import get_all_models_status, segment_hsie_image, CLASS_NAMES

logger = logging.getLogger("dl_testing_portal")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Canopy DL Testing Studio", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _execute_prediction(
    pred_id: str,
    orig_filename: str,
    image_bytes: bytes,
    model_key: str = "model1",
    already_hsie: bool = False,
    canopy_gate: bool = True,
    conf_mode: str = "tta_field",
    conf_override: Optional[float] = None,
) -> Dict[str, Any]:
    t_total = time.perf_counter()
    np_buf = np.frombuffer(image_bytes, dtype=np.uint8)
    raw_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if raw_bgr is None:
        raise ValueError("Uploaded file could not be decoded as a valid image.")

    h, w = raw_bgr.shape[:2]
    pred_dir = REALTIME_DIR / pred_id
    pred_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(pred_dir / "raw.png"), raw_bgr)

    canopy_check = {"is_canopy": True, "hsv_veg_pct": None, "exg_pct": None, "reason": "Bypassed (HSIE input or gate disabled)."}
    if canopy_gate and not already_hsie:
        canopy_check = check_plant_canopy_presence(raw_bgr)
        if not canopy_check["is_canopy"]:
            # Render clean banner on resized raw image without running Mask R-CNN
            max_side = max(h, w)
            scale = min(1.0, 1280.0 / max_side) if max_side > 1280 else 1.0
            disp = cv2.resize(raw_bgr, (max(1, int(round(w * scale))), max(1, int(round(h * scale)))), interpolation=cv2.INTER_AREA)
            cv2.rectangle(disp, (0, 0), (disp.shape[1], 42), (30, 41, 59), -1)
            cv2.putText(disp, f"Canopy Gate: {canopy_check['reason']}", (12, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (56, 189, 248), 2, cv2.LINE_AA)
            cv2.imwrite(str(pred_dir / "segmented_raw.png"), disp)

            empty_counts = {cname: 0 for cname in CLASS_NAMES[1:]}
            empty_counts["total"] = 0
            total_ms = round((time.perf_counter() - t_total) * 1000.0, 1)
            result = {
                "pred_id": pred_id,
                "filename": orig_filename,
                "width": w,
                "height": h,
                "model_key": model_key,
                "model_display_name": MODEL_SPECS[model_key]["display_name"],
                "already_hsie": already_hsie,
                "canopy_detected": False,
                "canopy_check": canopy_check,
                "created_at": time.time(),
                "timings_ms": {"hsie_ms": 0.0, "seg_ms": 0.0, "total_ms": total_ms},
                "counts": empty_counts,
                "detections": [],
                "urls": {
                    "raw_url": f"/api/realtime/files/{pred_id}/raw.png",
                    "hsie_url": None,
                    "depth_url": None,
                    "hsi_url": None,
                    "segmented_raw_url": f"/api/realtime/files/{pred_id}/segmented_raw.png",
                    "segmented_hsie_url": None,
                },
            }
            with open(pred_dir / "result.json", "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2)
            return result

    hsie_ms = 0.0
    if already_hsie:
        hsie_bgr = raw_bgr
        cv2.imwrite(str(pred_dir / "hsie.png"), hsie_bgr)
        has_depth = False
    else:
        t_hsie = time.perf_counter()
        hsie_data = generate_hsie_outputs(raw_bgr)
        hsie_ms = round((time.perf_counter() - t_hsie) * 1000.0, 1)
        hsie_bgr = hsie_data["hsie_bgr"]
        cv2.imwrite(str(pred_dir / "hsie.png"), hsie_bgr)
        cv2.imwrite(str(pred_dir / "depth.png"), hsie_data["depth_u8"])
        cv2.imwrite(str(pred_dir / "hsi.png"), hsie_data["hsi_bgr"])
        has_depth = True

    seg_res = segment_hsie_image(
        hsie_bgr,
        model_key=model_key,
        display_base_bgr=raw_bgr,
        secondary_display_bgr=hsie_bgr,
        conf_mode=conf_mode,
        conf_override=conf_override,
    )
    cv2.imwrite(str(pred_dir / "segmented_raw.png"), seg_res["overlay_bgr"])
    cv2.imwrite(str(pred_dir / "segmented_hsie.png"), seg_res["secondary_overlay_bgr"])

    total_ms = round((time.perf_counter() - t_total) * 1000.0, 1)
    result = {
        "pred_id": pred_id,
        "filename": orig_filename,
        "width": w,
        "height": h,
        "model_key": model_key,
        "model_display_name": seg_res["model_display_name"],
        "already_hsie": already_hsie,
        "canopy_detected": True,
        "canopy_check": canopy_check,
        "created_at": time.time(),
        "timings_ms": {"hsie_ms": hsie_ms, "seg_ms": seg_res["seg_ms"], "total_ms": total_ms},
        "counts": seg_res["counts"],
        "detections": seg_res["detections"],
        "urls": {
            "raw_url": f"/api/realtime/files/{pred_id}/raw.png",
            "hsie_url": f"/api/realtime/files/{pred_id}/hsie.png",
            "depth_url": f"/api/realtime/files/{pred_id}/depth.png" if has_depth else None,
            "hsi_url": f"/api/realtime/files/{pred_id}/hsi.png" if has_depth else None,
            "segmented_raw_url": f"/api/realtime/files/{pred_id}/segmented_raw.png",
            "segmented_hsie_url": f"/api/realtime/files/{pred_id}/segmented_hsie.png",
        },
    }
    with open(pred_dir / "result.json", "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


@app.get("/api/model/status")
async def api_model_status():
    return get_all_models_status()


@app.post("/api/predict")
async def predict_image(
    file: UploadFile = File(...),
    model_key: str = Form("model1"),
    already_hsie: bool = Form(False),
    canopy_gate: bool = Form(True),
    conf_mode: str = Form("tta_field"),
    conf_override: Optional[float] = Form(None),
):
    if model_key not in MODEL_SPECS:
        raise HTTPException(status_code=400, detail=f"Invalid model_key '{model_key}'.")

    ext = Path(file.filename or "capture.jpg").suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=400, detail=f"Unsupported file type '{ext}'.")

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(image_bytes) > MAX_IMAGE_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 50 MB size limit.")

    pred_id = f"pred_{int(time.time())}_{uuid.uuid4().hex[:6]}"
    try:
        return await run_in_threadpool(
            _execute_prediction,
            pred_id,
            file.filename or f"{pred_id}{ext}",
            image_bytes,
            model_key,
            already_hsie,
            canopy_gate,
            conf_mode,
            conf_override,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except Exception as exc:
        logger.exception(f"Prediction failed: {exc}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(exc)}")


@app.get("/api/realtime/history")
async def get_history():
    items = []
    if REALTIME_DIR.exists():
        for res_file in REALTIME_DIR.glob("pred_*/result.json"):
            try:
                with open(res_file, "r", encoding="utf-8") as f:
                    items.append(json.load(f))
            except Exception:
                continue
    items.sort(key=lambda x: -x.get("created_at", 0))
    return {"items": items[:20]}


@app.get("/api/realtime/files/{pred_id}/{filename}")
async def serve_realtime_file(pred_id: str, filename: str):
    allowed = {"raw.png", "hsie.png", "depth.png", "hsi.png", "segmented_raw.png", "segmented_hsie.png"}
    if filename not in allowed:
        raise HTTPException(status_code=400, detail="Invalid filename.")
    target = REALTIME_DIR / pred_id / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="File not found.")
    return FileResponse(str(target))


FRONTEND_DIR = BASE_DIR / "frontend"
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/")
async def serve_index():
    return FileResponse(str(FRONTEND_DIR / "index.html"))
