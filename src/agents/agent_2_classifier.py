"""
============================================================================
 CLASSIFIER AGENT — ResNet-50 Inference + Grad-CAM
============================================================================
 Agent 2 of 7 in the diagnostic pipeline.

 Responsibilities:
   1. Call ModelService.predict() to get 4-class probabilities
   2. Generate Grad-CAM heatmap for the predicted class
   3. Save Grad-CAM to disk for the Report Agent to reference
   4. Write prediction results and Grad-CAM path to state
============================================================================
"""

from pathlib import Path
from datetime import datetime

from src.agents.agent_0_state import DiagnosticState
from src.model_service import ModelService
from src.config import OUTPUT_DIR


# ─────────────────────────────────────────────────────────────────────────────
# Module-level model service (loaded once, reused across calls)
# ─────────────────────────────────────────────────────────────────────────────
_model_service: ModelService | None = None


def _get_model_service() -> ModelService:
    """Lazy-load the model service (singleton pattern)."""
    global _model_service
    if _model_service is None:
        _model_service = ModelService()
    return _model_service


# ─────────────────────────────────────────────────────────────────────────────
# 🔬 CLASSIFIER AGENT NODE
# ─────────────────────────────────────────────────────────────────────────────
def classifier_agent(state: DiagnosticState) -> dict:
    """
    Runs the trained ResNet-50 model on the CT scan image.

    Steps:
      1. Load image and run inference through ModelService
      2. Get 4-class probabilities, confidence, entropy, margin
      3. Generate Grad-CAM heatmap for the predicted class
      4. Save heatmap to the legacy reports folder

    Returns:
        Updated state fields: prediction, grad_cam_path, agent_trace
    """
    image_path = state["image_path"]

    # ── Skip if preprocessing failed ─────────────────────────────────────
    if not state.get("is_valid_image", False):
        return {
            "prediction": None,
            "grad_cam_path": None,
            "agent_trace": [{
                "agent": "classifier",
                "status": "SKIPPED",
                "reason": "Image failed preprocessing validation",
            }],
        }

    try:
        # ── Step 1: Run prediction ───────────────────────────────────────
        service = _get_model_service()
        prediction = service.predict(image_path)

        # ── Step 2: Generate Grad-CAM ────────────────────────────────────
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        image_stem = Path(image_path).stem.replace(" ", "_")
        gradcam_filename = f"gradcam_{image_stem}_{timestamp}.png"
        gradcam_path = OUTPUT_DIR / "gradcam" / gradcam_filename

        service.get_gradcam(image_path, save_path=str(gradcam_path))

        # ── Return updated state ─────────────────────────────────────────
        return {
            "prediction": prediction,
            "grad_cam_path": str(gradcam_path),
            "agent_trace": [{
                "agent": "classifier",
                "status": "COMPLETED",
                "predicted_class": prediction["predicted_label"],
                "confidence": prediction["confidence"],
                "entropy": prediction["entropy"],
                "margin": prediction["margin"],
            }],
        }

    except Exception as e:
        return {
            "prediction": None,
            "grad_cam_path": None,
            "error": f"Classifier agent error: {str(e)}",
            "agent_trace": [{
                "agent": "classifier",
                "status": "ERROR",
                "reason": str(e),
            }],
        }
