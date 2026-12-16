"""
============================================================================
 PREPROCESSING AGENT — Image Validation & Quality Check
============================================================================
 Agent 1 of 7 in the diagnostic pipeline.

 Responsibilities:
   1. Verify the image file exists and can be opened
   2. Check image dimensions and format are valid
   3. Basic quality checks (not too dark, not too bright, not corrupt)
   4. Log preprocessing status to the agent trace

 This agent DOES NOT modify the image — the ModelService handles
 resizing and normalization internally.
============================================================================
"""

import os
import numpy as np
from PIL import Image
from pathlib import Path

from src.agents.agent_0_state import DiagnosticState
from src.config import IMAGE_SIZE


# ─────────────────────────────────────────────────────────────────────────────
# 🔧 PREPROCESSING AGENT NODE
# ─────────────────────────────────────────────────────────────────────────────
def preprocessing_agent(state: DiagnosticState) -> dict:
    """
    Validates the input CT scan image before classification.

    Checks performed:
      1. File exists and is readable
      2. File is a valid image format (PNG, JPG, JPEG)
      3. Image can be opened and has 3 color channels
      4. Image is not too small (minimum 32x32)
      5. Image is not completely black or white (quality check)

    Returns:
        Updated state fields: is_valid_image, preprocessing_notes, agent_trace
    """
    image_path = state["image_path"]
    notes = []

    # ── Check 1: File exists ─────────────────────────────────────────────
    if not os.path.exists(image_path):
        return {
            "is_valid_image": False,
            "preprocessing_notes": f"❌ File not found: {image_path}",
            "agent_trace": [{"agent": "preprocessing", "status": "FAILED", "reason": "File not found"}],
        }

    # ── Check 2: Valid image format ──────────────────────────────────────
    valid_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
    ext = Path(image_path).suffix.lower()
    if ext not in valid_extensions:
        return {
            "is_valid_image": False,
            "preprocessing_notes": f"❌ Unsupported format: {ext}. Expected: {valid_extensions}",
            "agent_trace": [{"agent": "preprocessing", "status": "FAILED", "reason": f"Bad format: {ext}"}],
        }

    # ── Check 3: Image can be opened ─────────────────────────────────────
    try:
        img = Image.open(image_path).convert("RGB")
        width, height = img.size
        notes.append(f"Original size: {width}x{height}")
    except Exception as e:
        return {
            "is_valid_image": False,
            "preprocessing_notes": f"❌ Cannot open image: {e}",
            "agent_trace": [{"agent": "preprocessing", "status": "FAILED", "reason": str(e)}],
        }

    # ── Check 4: Minimum dimensions ──────────────────────────────────────
    if width < 32 or height < 32:
        return {
            "is_valid_image": False,
            "preprocessing_notes": f"❌ Image too small: {width}x{height}. Minimum is 32x32.",
            "agent_trace": [{"agent": "preprocessing", "status": "FAILED", "reason": "Image too small"}],
        }

    # ── Check 5: Quality — not all black or all white ────────────────────
    img_array = np.array(img)
    mean_intensity = img_array.mean()

    if mean_intensity < 5:
        notes.append("⚠️ Warning: Image appears nearly black")
    elif mean_intensity > 250:
        notes.append("⚠️ Warning: Image appears nearly white (overexposed)")
    else:
        notes.append(f"Mean intensity: {mean_intensity:.1f} (OK)")

    # ── Check 6: Standard deviation — not a flat image ───────────────────
    std_intensity = img_array.std()
    if std_intensity < 2:
        notes.append("⚠️ Warning: Very low contrast (possibly blank)")

    # ── All checks passed ────────────────────────────────────────────────
    notes_str = " | ".join(notes)

    return {
        "is_valid_image": True,
        "preprocessing_notes": f"✅ Image validated. {notes_str}",
        "agent_trace": [{
            "agent": "preprocessing",
            "status": "PASSED",
            "original_size": f"{width}x{height}",
            "mean_intensity": round(mean_intensity, 1),
        }],
    }
