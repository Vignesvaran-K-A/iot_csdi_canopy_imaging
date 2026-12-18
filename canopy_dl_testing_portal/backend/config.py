import os
from pathlib import Path
import torch

BASE_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = BASE_DIR.parent
DATA_DIR = BASE_DIR / "data"
REALTIME_DIR = DATA_DIR / "realtime"
REALTIME_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
MAX_IMAGE_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB

DEPTH_MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODEL_SPECS = {
    "model1": {
        "display_name": "Model 1 (Attention-Deformable Mask R-CNN)",
        "weights_filename": "canopy_model1_attn_deform_maskrcnn.pth",
        "calib_filename": "canopy_model1_attn_deform_maskrcnn_calibration.json",
        "env_weights": "CANOPY_MODEL1_WEIGHTS",
        "env_calib": "CANOPY_MODEL1_CALIBRATION",
    },
    "baseline": {
        "display_name": "Baseline (Mask R-CNN ResNet-50-FPN)",
        "weights_filename": "canopy_maskrcnn.pth",
        "calib_filename": None,
        "env_weights": "CANOPY_BASELINE_WEIGHTS",
        "env_calib": None,
    },
}

WEIGHT_SEARCH_DIRS = [
    BASE_DIR / "weights",
    REPO_ROOT / "pilot_model_training",
    REPO_ROOT,
    Path(r"D:\canopy_project"),
]


def resolve_artifact_path(env_var: str | None, filename: str | None) -> Path | None:
    """Resolves weights or calibration JSON from env var or standard project directories."""
    if not filename:
        return None
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val and Path(env_val).exists():
            return Path(env_val)
    for directory in WEIGHT_SEARCH_DIRS:
        candidate = directory / filename
        if candidate.exists():
            return candidate
    return None
