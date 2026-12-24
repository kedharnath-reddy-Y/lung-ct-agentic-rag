"""V5 review graph. The shared RAG steps receive a general screening topic."""
from io import BytesIO
from typing import TypedDict

import numpy as np
from PIL import Image

from src import locator_v5 as v5
from src.agents.agent_0_state import ReviewState
from src.agents.global_supervisor import build_supervised_graph
from src.rag.presentation import source_name


EXPORT_WARNING = ("Experimental PNG/JPG input. V5 cannot verify the CT window or original intensity "
                  "values. Scores, Grad-CAM and outlines may be unreliable. Prefer DICOM.")


class SliceInput(TypedDict, total=False):
    example: int
    dicom: bytes
    export_bytes: bytes


class SliceState(ReviewState, total=False):
    last_worker: str
    next_worker: str
    failure: str
    attempts: dict[str, int]
    decisions: list[dict]
    audit_report: bool
    dicom: bytes
    export_bytes: bytes
    is_export: bool
    example: int
    image: np.ndarray
    views: dict
    interpretation: str


def trace(agent, status, reason):
    return [{"agent": agent, "status": status, "reason": reason}]


def preprocess(state):
    exported = state.get("export_bytes") is not None and state.get("example") is None
    try:
        if state.get("example") is not None:
            with np.load(v5.ASSETS / "examples.npz", allow_pickle=False) as data:
                image = data["images"][state["example"]]
            note = "Held-out LUNG1 slice verified against the V5 manifest."
        elif exported:
            image = v5.read_export(state["export_bytes"])
            note = "PNG/JPG converted to grayscale and resized. CT orientation and window unverified."
        else:
            image = v5.read_dicom(state["dicom"])
            note = "Single axial CT converted to Hounsfield units and windowed for V5."
        if image.shape != (320, 320) or image.dtype != np.uint8 or image.max() == image.min():
            raise ValueError("Invalid image")
    except Exception:
        # Malformed files can raise decoder-specific exceptions. Never echo DICOM headers.
        message = ("Demo images unavailable." if state.get("example") is not None else
                   "Use a de-identified single-frame axial CT DICOM with orientation and rescale tags. "
                   "Localizers, blank images and unsupported compression cannot be processed.")
        if exported:
            message = ("Use a single nonblank 8-bit PNG or JPEG without transparency, "
                       "64–4096 pixels per side. For raw CT values use DICOM.")
        return dict(is_valid_image=False, error=message, dicom=b"", export_bytes=b"",
                    agent_trace=trace("preprocessing", "Rejected", message))
    return dict(is_valid_image=True, image=image, dicom=b"", export_bytes=b"", is_export=exported,
                agent_trace=trace("preprocessing", "Ready", note))


def png(rgb):
    output = BytesIO()
    Image.fromarray(rgb).save(output, format="PNG")
    return output.getvalue()


def classify(state):
    image = state["image"]
    result = v5.predict(image[None])
    _, config = v5.load_locator()
    mask, heat = result["mask"][0], result["shifted"][0]
    marker, peak = v5.mask_point(mask), v5.peak_point(heat)
    score = float(result["score"][0])
    cutoff = config["score_threshold"]
    scores = result["views"][0]
    flagged = score >= cutoff
    pred = dict(model="V5", score=score, cutoff=cutoff, mask_cutoff=config["mask_threshold"],
                flagged=flagged, low=float(scores.min()), high=float(scores.max()),
                marker=marker, peak=peak, peak_inside=bool(peak is not None and mask[peak]),
                mask_pixels=int(mask.sum()))
    views = v5.render(image, mask, heat, marker)
    return dict(prediction=pred, views={k: png(v) for k, v in views.items()},
                agent_trace=trace("classifier", "Flagged" if flagged else "Below cutoff",
                                  "ResNet18 and ResNet34 · Five aligned Grad-CAM views."))


def check_consistency(state):
    p = state["prediction"]
    reasons = [EXPORT_WARNING] if state.get("is_export") else []
    if p["low"] < p["cutoff"] <= p["high"]:
        reasons.append("A small image shift changed the decision.")
    if p["flagged"] != bool(p["mask_pixels"]):
        reasons.append("The slice decision and predicted mask disagree.")
    if p["flagged"] and p["peak"] is None:
        reasons.append("The flagged slice has no positive Grad-CAM activation.")
    elif p["marker"] is not None and p["peak"] is not None and not p["peak_inside"]:
        reasons.append("The heatmap peak is outside the predicted mask.")
    reason = " ".join(reasons)
    topic = "false-positive screening results" if p["flagged"] else "false-negative screening results"
    return dict(needs_escalation=bool(reasons), escalation_reason=reason, topic=topic,
                agent_trace=trace("uncertainty_gate", "Review" if reasons else "Stable",
                                  reason or "No disagreement detected by the consistency checks."))


def report(state):
    p = state["prediction"]
    text = ("V5 flagged this slice for possible primary tumor evidence. A false alarm is possible."
            if p["flagged"] else
            "V5 did not flag this slice. A tumor may be missed or visible on other slices.")
    text += " The score cannot establish a diagnosis or identify a cancer type."
    lines = ["Lung CT research / V5", text,
             slice_score_line(p),
             f"Five-view range {p['low']:.3f} to {p['high']:.3f}",
             f"Mask threshold {p['mask_cutoff']:.2f}  |  {p['mask_pixels']} pixels at 320 x 320",
             "Yellow dot marks the interior of the largest predicted region." if p["marker"] is not None
             else "No predicted region or mask marker.",
             "Warm colors show shift-averaged Grad-CAM." if p["peak"] is not None
             else "No positive Grad-CAM activation.",
             state["escalation_reason"], "Research only. A specialist must review the complete scan.",
             "", "General screening background", state["clinical_reasoning"]]
    for fact in state.get("reference_facts", []):
        doc = state["retrieved_evidence"][fact["citation"]-1]
        lines.append(f"[{fact['citation']}] {source_name(doc)}  {doc['url']}")
    return dict(interpretation=text, final_report="\n".join(lines),
                agent_trace=trace("report", "Ready", "Slice results and verified background assembled."))


def valid_slice_output(state):
    pred = state.get("prediction") or {}
    return (all(np.isfinite(pred.get(k, np.nan)) for k in ("score", "low", "high"))
            and set(state.get("views", {})) == {"Original", "Grad-CAM", "Mask", "Combined"})


def slice_score_line(p):
    return f"Slice score {p['score']:.3f}  |  Cutoff {p['cutoff']:.2f}"


def build_slice_graph():
    return build_supervised_graph(SliceState, SliceInput, preprocess, classify, check_consistency, report)


slice_pipeline = build_slice_graph()
