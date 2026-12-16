"""
============================================================================
 UNCERTAINTY GATE AGENT — Confidence & Risk Assessment
============================================================================
 Agent 3 of 7 in the diagnostic pipeline.

 This is the "safety valve" of the system. It decides whether the
 model's prediction is trustworthy enough to proceed, or if the case
 should be escalated to a human radiologist.

 Decision logic:
   - HIGH confidence + good margin → proceed to reasoning
   - LOW confidence / high entropy / small margin → escalate to doctor

 Risk levels:
   - "low"      → confident and clear prediction
   - "medium"   → somewhat uncertain, proceed with caution
   - "high"     → uncertain, needs RAG evidence support
   - "critical" → very uncertain, MUST escalate to human doctor
============================================================================
"""

from src.agents.agent_0_state import DiagnosticState
from src.config import (
    CONFIDENCE_THRESHOLD,
    ENTROPY_THRESHOLD,
    MARGIN_THRESHOLD,
)


# ─────────────────────────────────────────────────────────────────────────────
# ⚖️ UNCERTAINTY GATE AGENT NODE
# ─────────────────────────────────────────────────────────────────────────────
def uncertainty_gate_agent(state: DiagnosticState) -> dict:
    """
    Evaluates the classifier's prediction confidence and decides
    whether to proceed normally or escalate to a human doctor.

    Metrics evaluated:
      1. Confidence: probability of the top predicted class
      2. Entropy: Shannon entropy of the probability distribution
      3. Margin: gap between top-1 and top-2 class probabilities

    Decision matrix:
      ┌─────────────────┬────────────┬────────────┬──────────────┐
      │ Confidence       │ Entropy    │ Margin     │ Risk Level   │
      ├─────────────────┼────────────┼────────────┼──────────────┤
      │ ≥ 0.85          │ < 0.5      │ ≥ 0.30     │ low          │
      │ ≥ 0.65          │ < 1.0      │ ≥ 0.15     │ medium       │
      │ ≥ 0.50          │ any        │ any        │ high         │
      │ < 0.50          │ ≥ 1.0      │ < 0.15     │ critical     │
      └─────────────────┴────────────┴────────────┴──────────────┘

    Returns:
        Updated state fields: needs_escalation, escalation_reason, risk_level, agent_trace
    """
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
    if entropy > ENTROPY_THRESHOLD:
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
