"""
============================================================================
 CONFIG.PY — Global Configuration for the Agentic Pipeline
============================================================================
 Centralizes all paths, model settings, class labels, and thresholds
 so every agent reads from one place.
============================================================================
"""

from pathlib import Path

from dotenv import load_dotenv

# ─────────────────────────────────────────────────────────────────────────────
# 📁 PROJECT PATHS
# ─────────────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent  # majorProject/
load_dotenv(PROJECT_ROOT / ".env")
# Earlier four-class experiments are optional for the V5 app.
EARLY_RUNS = PROJECT_ROOT / "Experiments" / "Classification" / "Early runs"
MODEL_DIR = EARLY_RUNS / "Local training" / "outputs" / "models"
MODEL_PATH = MODEL_DIR / "best_resnet50.pth"
DATA_DIR = PROJECT_ROOT / "Data" / "Kaggle" / "Images"
OUTPUT_DIR = EARLY_RUNS / "Legacy reports"
if MODEL_DIR.is_dir() or DATA_DIR.is_dir():
    for name in ("reports", "gradcam", "logs"):
        (OUTPUT_DIR / name).mkdir(parents=True, exist_ok=True)

# ─────────────────────────────────────────────────────────────────────────────
# 🏷️ DIAGNOSTIC CLASS LABELS (must match training order)
# ─────────────────────────────────────────────────────────────────────────────
CLASSES = [
    "adenocarcinoma",
    "large.cell.carcinoma",
    "normal",
    "squamous.cell.carcinoma",
]

CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}
NUM_CLASSES  = len(CLASSES)

# Human-readable display names
CLASS_DISPLAY_NAMES = {
    "adenocarcinoma":          "Adenocarcinoma",
    "large.cell.carcinoma":    "Large Cell Carcinoma",
    "normal":                  "Normal Pulmonary Tissue",
    "squamous.cell.carcinoma": "Squamous Cell Carcinoma",
}

# ─────────────────────────────────────────────────────────────────────────────
# 🖼️ IMAGE SETTINGS (must match training config)
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE = 224  # v2 uses 224x224

# ─────────────────────────────────────────────────────────────────────────────
# ⚖️ UNCERTAINTY THRESHOLDS (for the Uncertainty Gate Agent)
# ─────────────────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.65   # Below this → flag as uncertain
ENTROPY_THRESHOLD    = 1.0    # Above this → too much confusion
MARGIN_THRESHOLD     = 0.15   # Margin between top-2 classes; below → ambiguous

