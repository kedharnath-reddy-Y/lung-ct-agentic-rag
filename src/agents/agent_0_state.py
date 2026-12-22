"""
============================================================================
 AGENT_0_STATE.PY — Shared State Schema for the LangGraph Pipeline
============================================================================
 This defines the TypedDict that flows through every agent node.
 Think of it as the "medical chart" that each agent reads and writes to.

 Every agent receives the full state and returns ONLY the fields
 it wants to update. LangGraph merges the updates automatically.
============================================================================
"""

from typing import TypedDict, Optional
from typing import Annotated
import operator


# ─────────────────────────────────────────────────────────────────────────────
# 📋 DIAGNOSTIC STATE — the data flowing through the agent graph
# ─────────────────────────────────────────────────────────────────────────────
class DiagnosticState(TypedDict):
    """
    Shared state passed between all agents in the pipeline.

    Fields are grouped by which agent typically writes them:

    [Input]
        image_path          - Path to the CT scan image file

    [Preprocessing Agent]
        is_valid_image      - Whether the image passed quality checks
        preprocessing_notes - Any issues found during preprocessing

    [Classifier Agent]
        prediction          - Full prediction dict from ModelService
        grad_cam_path       - Path to saved Grad-CAM heatmap image

    [Uncertainty Gate Agent]
        needs_escalation    - True if model confidence is too low
        escalation_reason   - Why escalation was triggered
        risk_level          - "low", "medium", "high", "critical"

    [Retrieval Agent (Phase 3 — RAG)]
        retrieved_evidence  - List of relevant medical text chunks

    [Reasoning Agent]
        clinical_reasoning  - LLM-generated diagnostic explanation

    [Verifier Agent]
        verification_result - Whether claims match evidence
        verification_notes  - Details of any unsupported claims

    [Report Agent]
        final_report        - Complete clinician-readable report

    [Logging]
        agent_trace         - Ordered list of agent actions (for debugging)
        error               - Any error message if pipeline fails
    """

    # ── Input ────────────────────────────────────────────────────────────
    image_path: str

    # ── Preprocessing Agent ──────────────────────────────────────────────
    is_valid_image: Optional[bool]
    preprocessing_notes: Optional[str]

    # ── Classifier Agent ─────────────────────────────────────────────────
    prediction: Optional[dict]
    grad_cam_path: Optional[str]

    # ── Uncertainty Gate Agent ───────────────────────────────────────────
    needs_escalation: Optional[bool]
    escalation_reason: Optional[str]
    risk_level: Optional[str]

    # ── Retrieval Agent (RAG — Phase 3) ──────────────────────────────────
    action: str
    retry: bool
    topic: Optional[str]
    retrieved_evidence: Optional[list]

    # ── Reasoning Agent ──────────────────────────────────────────────────
    explanation: Optional[dict]
    reference_facts: list[dict]
    clinical_reasoning: Optional[str]

    # ── Verifier Agent ───────────────────────────────────────────────────
    verification_result: Optional[bool]
    verification_notes: Optional[str]

    # ── Report Agent ─────────────────────────────────────────────────────
    final_report: Optional[str]

    # ── Logging ──────────────────────────────────────────────────────────
    agent_trace: Annotated[list, operator.add]  # Auto-appends across agents
    error: Optional[str]
