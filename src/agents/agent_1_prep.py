"""Screen uploads against the appearance of the project's chest CT images."""

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from src.agents.agent_0_state import DiagnosticState
from src.config import DATA_DIR
from src.rag.build import CORPUS

FORMATS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff"}
MIN_SIMILARITY = 0.48


def image_pattern(image):
    # Compare coarse anatomy independently of brightness and contrast.
    pixels = np.asarray(image.convert("L").resize((20, 20), Image.Resampling.BOX),
                        dtype=np.float32).flatten()
    pixels -= pixels.mean()
    return pixels / max(np.linalg.norm(pixels), 1e-6)


@lru_cache(maxsize=1)
def training_patterns():
    # Cloud deployments use the same normalized 20 x 20 patterns.
    bundled = CORPUS.with_name("ct_patterns.npy")
    if not (DATA_DIR / "train").exists() and bundled.exists():
        return np.load(bundled, allow_pickle=False)
    patterns = []
    for path in (DATA_DIR / "train").glob("*/*"):
        if path.suffix.lower() in FORMATS:
            with Image.open(path) as image:
                patterns.append(image_pattern(image))
    if not patterns:
        raise FileNotFoundError("Missing CT training images")
    return np.stack(patterns)


def reject(reason):
    return {
        "is_valid_image": False,
        "preprocessing_notes": reason,
        "agent_trace": [{"agent": "preprocessing", "status": "FAILED", "reason": reason}],
    }


def preprocessing_agent(state: DiagnosticState) -> dict:
    path = Path(state["image_path"])
    if not path.is_file():
        return reject("File not found.")
    if path.suffix.lower() not in FORMATS:
        return reject("Unsupported image format.")

    try:
        with Image.open(path) as image:
            if image.width * image.height > 4_000_000:
                return reject("Use a slice with at most four million pixels.")
            if min(image.size) < 32:
                return reject("Image too small. Upload a larger chest CT slice.")
            sample = np.asarray(image.convert("RGB").resize((96, 96)))
            pattern = image_pattern(image)
    except (OSError, ValueError, Image.DecompressionBombError):
        return reject("Could not read the image. Upload a valid chest CT slice.")

    # Allow small colored annotations, but reject photos and flat graphics.
    colored = np.mean(np.ptp(sample, axis=2) > 20)
    # Second differences measure fine detail even on smooth gradients.
    detail = np.diff(sample[:, :, 0].astype(float), n=2, axis=0)
    texture = np.mean(np.abs(detail) > 12)
    invalid = "This image does not resemble a chest CT. Upload a single axial chest CT slice."
    if colored > 0.02 or texture < 0.04:
        return reject(invalid)

    try:
        similarity = float(np.max(training_patterns() @ pattern))
    except (OSError, Image.DecompressionBombError):
        return reject("CT validation unavailable. Check the reference images in Data/Kaggle/Images/train.")
    if similarity < MIN_SIMILARITY:
        return reject(invalid)

    return {
        "is_valid_image": True,
        "preprocessing_notes": "Passed chest CT appearance checks.",
        "agent_trace": [{"agent": "preprocessing", "status": "PASSED",
                         "similarity": round(similarity, 3)}],
    }
