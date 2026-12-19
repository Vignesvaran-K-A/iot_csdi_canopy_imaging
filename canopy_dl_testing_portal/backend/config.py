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
    "model3": {
        "display_name": "Model 3 (Hybrid ConvNeXt + Transformer)",
        "weights_filename": "canopy_model3_convnext_hybrid.pth",
        "fallback_path": Path(r"D:\canopy_model3_hybrid\runs\hsie\best.pt"),
        "calib_filename": "model3_calibration.json",
        "calib_fallback_path": Path(r"D:\canopy_model3_hybrid\runs\hsie\model3_calibration.json"),
        "env_weights": "CANOPY_MODEL3_WEIGHTS",
        "env_calib": "CANOPY_MODEL3_CALIBRATION",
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
    Path(r"D:\canopy_model3_hybrid\runs\hsie"),
]


def resolve_artifact_path(env_var: str | None, filename: str | None, fallback_path: Path | None = None) -> Path | None:
    """Resolves weights or calibration JSON from env var, standard directories, or explicit fallback."""
    if env_var:
        env_val = os.environ.get(env_var)
        if env_val and Path(env_val).exists():
            return Path(env_val)
    if filename:
        for directory in WEIGHT_SEARCH_DIRS:
            candidate = directory / filename
            if candidate.exists():
                return candidate
    if fallback_path and fallback_path.exists():
        return fallback_path
    return None
