"""LangGraph state. Each worker returns only the fields it updates."""
import operator
from typing import Annotated, TypedDict

import numpy as np


class Upload(TypedDict):
    """The only fields a caller can supply to the four-class graph."""
    upload: bytes
    dicom_input: bool


class ReviewState(TypedDict, total=False):
    """Fields become available as the workers finish."""
    is_valid_image: bool
    prediction: dict | None
    needs_escalation: bool
    escalation_reason: str
    risk_level: str

    topic: str
    retrieved_evidence: list[dict]
    explanation: dict | None
    reference_facts: list[dict]
    clinical_reasoning: str
    verification_result: bool
    verification_notes: str
    final_report: str

    # LangGraph appends trace entries instead of replacing earlier steps.
    agent_trace: Annotated[list[dict], operator.add]
    action: str
    retry: bool
    error: str


class State(ReviewState, Upload, total=False):
    """Four-class workflow, kept in memory for one upload."""
    classification: bool
    route: str
    image: np.ndarray
    views: dict[str, bytes]
    interpretation: str
    last_worker: str
    next_worker: str
    attempts: dict[str, int]
    decisions: list[dict]
    failure: str


class DiagnosticState(ReviewState, total=False):
    """Legacy file-based workflow only."""
    image_path: str
    preprocessing_notes: str
    grad_cam_path: str
