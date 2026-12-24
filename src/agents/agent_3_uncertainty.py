"""Estimate uncertainty in the four scores. Risk here refers to model error."""
from src.agents.agent_0_state import ReviewState
from src.config import (
    CONFIDENCE_THRESHOLD,
    ENTROPY_THRESHOLD,
    MARGIN_THRESHOLD,
)


def uncertainty_gate_agent(state: ReviewState) -> dict:
    prediction = state.get("prediction")

    # ── Handle missing prediction ────────────────────────────────────────
    if prediction is None:
        return {
            "needs_escalation": True,
            "escalation_reason": "No prediction available — classifier failed",
            "risk_level": "critical",
            "agent_trace": [{
                "agent": "uncertainty_gate",
                "status": "ESCALATED",
                "reason": "No prediction available",
            }],
        }

    # ── Extract metrics ──────────────────────────────────────────────────
    confidence = prediction.get("confidence", 0.0)
    entropy    = prediction.get("entropy", 2.0)
    margin     = prediction.get("margin", 0.0)

    # ── Evaluate risk level ──────────────────────────────────────────────
    reasons = []

    # Check confidence
    if confidence < 0.50:
        reasons.append(f"Very low confidence: {confidence:.1%}")
    elif confidence < CONFIDENCE_THRESHOLD:
        reasons.append(f"Low confidence: {confidence:.1%} (threshold: {CONFIDENCE_THRESHOLD:.1%})")

    # Check entropy
    if entropy >= ENTROPY_THRESHOLD:
        reasons.append(f"High entropy: {entropy:.3f} (threshold: {ENTROPY_THRESHOLD})")

    # Check margin between top-2 classes
    if margin < MARGIN_THRESHOLD:
        reasons.append(f"Small margin between top-2 classes: {margin:.3f} (threshold: {MARGIN_THRESHOLD})")

    # ── Determine risk level ─────────────────────────────────────────────
    if confidence >= 0.85 and entropy < 0.5 and margin >= 0.30:
        risk_level = "low"
    elif confidence >= CONFIDENCE_THRESHOLD and entropy < ENTROPY_THRESHOLD and margin >= MARGIN_THRESHOLD:
        risk_level = "medium"
    elif confidence >= 0.50:
        risk_level = "high"
    else:
        risk_level = "critical"

    # ── Decide: escalate or proceed ──────────────────────────────────────
    needs_escalation = risk_level in ("high", "critical")
    escalation_reason = " | ".join(reasons) if reasons else "All metrics within acceptable range"

    return {
        "needs_escalation": needs_escalation,
        "escalation_reason": escalation_reason,
        "risk_level": risk_level,
        "agent_trace": [{
            "agent": "uncertainty_gate",
            "status": "ESCALATED" if needs_escalation else "PASSED",
            "risk_level": risk_level,
            "confidence": confidence,
            "entropy": entropy,
            "margin": margin,
            "reasons": reasons,
        }],
    }
