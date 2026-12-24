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
# Keep training data and local experiment outputs separate from the deployed checkpoint.
MODEL_DIR = PROJECT_ROOT / "src" / "models" / "kaggle"
MODEL_PATH = MODEL_DIR / "best_resnet50.pth"
DATA_DIR = PROJECT_ROOT / "Data" / "Kaggle" / "Images"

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
    "normal":                  "Normal",
    "squamous.cell.carcinoma": "Squamous Cell Carcinoma",
}

# ─────────────────────────────────────────────────────────────────────────────
# 🖼️ IMAGE SETTINGS (must match training config)
# ─────────────────────────────────────────────────────────────────────────────
IMAGE_SIZE = 224

# ─────────────────────────────────────────────────────────────────────────────
# ⚖️ UNCERTAINTY THRESHOLDS (for the Uncertainty Gate Agent)
# ─────────────────────────────────────────────────────────────────────────────
CONFIDENCE_THRESHOLD = 0.65   # Below this → flag as uncertain
ENTROPY_THRESHOLD    = 1.0    # Above this → too much confusion
MARGIN_THRESHOLD     = 0.15   # Margin between top-2 classes; below → ambiguous
