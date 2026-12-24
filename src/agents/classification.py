"""Single-image classification. Every agent hands control back to the supervisor."""
from functools import lru_cache
from io import BytesIO

import numpy as np
from PIL import Image

from src.model_service import ModelService
from src.config import MODEL_DIR, MARGIN_THRESHOLD
from src.agents.agent_0_state import State, Upload
from src.agents.agent_1_prep import image_pattern
from src.agents.agent_3_uncertainty import uncertainty_gate_agent
from src.agents.agent_7_report import classification_report
from src.agents.global_supervisor import build_supervised_graph


@lru_cache(maxsize=1)
def service():
    return ModelService()


class InputError(ValueError):
    """Only these messages may be shown to the user."""


def has_toolbar(gray):
    # Look for text inside a flat toolbar. Plain borders alone are common on CT exports.
    height = len(gray)
    for edge in (gray, gray[::-1]):
        band = edge[:height // 5]
        flat = np.mean(band == band[:, :1], axis=1) > .88
        if flat.sum() < max(5, height // 30):
            continue
        color = np.median(band[flat, 0])
        # Check inside the bar, excluding the boundary with the scan.
        last = np.flatnonzero(flat)[-1]
        ink = np.mean(np.abs(band[:last].astype(float) - color) > 40, axis=1)
        if color >= 5 and np.sum((ink > .005) & (ink < .4)) >= 3:
            return True
    return False


def decode(data, dicom):
    if not data or len(data) > 8 * 1024 * 1024:
        raise InputError("Choose a nonempty file up to 8 MB.")
    if dicom:
        from src.ct_input import read_axial
        gray = read_axial(data)
        rgb = np.repeat(gray[:, :, None], 3, axis=2)
    else:
        with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as image:
            if image.width * image.height > 4_000_000 or min(image.size) < 96:
                raise InputError("Use a CT export at least 96 pixels on each side and up to 4 megapixels.")
            if image.mode not in ("RGB", "L", "RGBA", "P") or getattr(image, "n_frames", 1) != 1:
                raise InputError("Use a single 8-bit PNG or JPEG slice.")
            if image.mode == "RGBA" or "transparency" in image.info:
                if image.convert("RGBA").getchannel("A").getextrema()[0] != 255:
                    raise InputError("Use a CT export without transparent pixels.")
            rgb = np.array(image.convert("RGB"))
            gray = np.array(image.convert("L"))
        if has_toolbar(gray) or np.mean(np.ptp(rgb, axis=2) > 20) > .02:
            raise InputError("Possible screenshot or color overlay. Upload the original grayscale chest CT slice.")
    if gray.std() < 5:
        raise InputError("The image is blank or too low in contrast.")
    # This similarity check is a coarse filter, including for DICOM without a body tag.
    patterns = np.load(MODEL_DIR / "train_patterns.npy", allow_pickle=False)
    similarity = (patterns @ image_pattern(Image.fromarray(gray))).max()
    if similarity < .32 or not .8 <= gray.shape[1] / gray.shape[0] <= 3:
        raise InputError("This image does not resemble the supported chest CT examples. Check the scan and view.")
    return rgb


def preprocess(state):
    try:
        image = decode(state["upload"], state["dicom_input"])
    except Exception as exc:
        message = ("Use a de-identified, uncompressed, single-frame axial chest CT DICOM."
                   if state["dicom_input"] else "Use a clear chest CT slice in PNG or JPEG format.")
        if isinstance(exc, InputError):
            message = str(exc)
        if isinstance(exc, FileNotFoundError):
            message = "The image validation files are unavailable. Please try again later."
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
    if result["risk_level"] == "critical":
        result["escalation_reason"] = ("No class reached 50%. The model cannot choose a reliable label. "
                                       "A specialist should review the full scan.")
    elif result["needs_escalation"]:
        margin = state["prediction"]["margin"]
        reason = (f"The top two scores are only {100 * margin:.1f} percentage points apart."
                  if margin < MARGIN_THRESHOLD else "The scores are spread across several classes.")
        result["escalation_reason"] = f"{reason} This result is inconclusive. A specialist should review the full scan."
    else:
        result["escalation_reason"] = "The model can still make mistakes. A specialist must review the full scan."
    return result


def build_graph():
    return build_supervised_graph(State, Upload, preprocess, classify, check, classification_report)
