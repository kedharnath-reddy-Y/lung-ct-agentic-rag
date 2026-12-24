"""Single-image classification. Every agent hands control back to the supervisor."""
from functools import lru_cache
from io import BytesIO
from typing import TypedDict

import numpy as np
from PIL import Image

from src.model_service import ModelService
from src.config import MODEL_DIR, MARGIN_THRESHOLD
from src.agents.agent_0_state import DiagnosticState
from src.agents.agent_1_prep import image_pattern
from src.agents.agent_3_uncertainty import uncertainty_gate_agent
from src.agents.agent_7_report import classification_report
from src.agents.global_supervisor import build_supervised_graph


class Upload(TypedDict):
    upload: bytes
    dicom_input: bool


class State(DiagnosticState, Upload, total=False):
    classification: bool
    image: np.ndarray
    views: dict
    interpretation: str
    last_worker: str
    next_worker: str
    attempts: dict
    decisions: list
    failure: str
    audit_report: bool


@lru_cache(maxsize=1)
def service():
    return ModelService()


def decode(data, dicom):
    if not data or len(data) > 8 * 1024 * 1024:
        raise ValueError("Invalid size")
    if dicom:
        from src.ct_input import read_axial
        return np.repeat(read_axial(data)[:, :, None], 3, axis=2)
    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
        if (image.width * image.height > 4_000_000 or min(image.size) < 32
                or image.mode not in ("RGB", "L", "RGBA", "P") or image.n_frames != 1):
            raise ValueError("Unsupported export")
        if image.mode == "RGBA" or "transparency" in image.info:
            if image.convert("RGBA").getchannel("A").getextrema()[0] != 255:
                raise ValueError("Transparency")
        rgb = np.array(image.convert("RGB"))
        # Coarse appearance filter, not a medical image authenticator.
        patterns = np.load(MODEL_DIR / "train_patterns.npy", allow_pickle=False)
        if np.mean(np.ptp(rgb, axis=2) > 20) > .02 or (patterns @ image_pattern(image)).max() < .32:
            raise ValueError("Unexpected image appearance")
        return rgb


def preprocess(state):
    try:
        image = decode(state["upload"], state["dicom_input"])
        if image.std() < 2:
            raise ValueError("No contrast")
    except Exception:
        # Do not expose decoder errors or identifying DICOM fields.
        message = ("Use a de-identified, uncompressed, single-frame axial chest CT DICOM."
                   if state["dicom_input"] else
                   "Use a clear chest CT slice in PNG or JPEG format, up to 4 megapixels.")
        return dict(upload=b"", is_valid_image=False, error=message,
                    agent_trace=[dict(agent="preprocessing", status="Rejected")])
    return dict(classification=True, upload=b"", is_valid_image=True, image=image,
                agent_trace=[dict(agent="preprocessing", status="Ready")])


def png(rgb):
    data = BytesIO()
    Image.fromarray(rgb).save(data, format="PNG")
    return data.getvalue()


def classify(state):
    pred, overlay = service().analyze(state["image"])
    return dict(prediction=pred, views={"Original": png(state["image"]), "Grad-CAM": png(overlay)},
                agent_trace=[dict(agent="classifier", status="Four scores")])


def check(state):
    result = uncertainty_gate_agent(state)
    result["topic"] = state["prediction"]["predicted_label"]
    if result["needs_escalation"]:
        margin = state["prediction"]["margin"]
        reason = (f"The top two scores are only {100 * margin:.1f} percentage points apart."
                  if margin < MARGIN_THRESHOLD else "The scores are spread across several classes.")
        result["escalation_reason"] = f"{reason} Treat this result as inconclusive."
    else:
        result["escalation_reason"] = "The model can still make mistakes. A specialist must review the full scan."
    return result


def build_graph():
    return build_supervised_graph(State, Upload, preprocess, classify, check, classification_report)
