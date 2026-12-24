"""
============================================================================
 REPORT AGENT — Clinician-Readable Report Generation
============================================================================
 Agent 7 of 7 in the diagnostic pipeline.

 Responsibilities:
   1. Compile all agent outputs into a final clinician-readable report
   2. Format the report in a clear, structured medical template
   3. Include: prediction, confidence, Grad-CAM reference, evidence,
      reasoning, verification status, and recommendations
   4. Save the report to disk as a text file

 This is the FINAL agent in the pipeline — its output is what
 the doctor or the frontend will display.
============================================================================
"""

from datetime import datetime
from pathlib import Path

from src.agents.agent_0_state import DiagnosticState
from src.config import OUTPUT_DIR
from src.rag.presentation import interpret_result, source_name


# ─────────────────────────────────────────────────────────────────────────────
# 📄 REPORT AGENT NODE
# ─────────────────────────────────────────────────────────────────────────────
def report_agent(state: DiagnosticState) -> dict:
    """
    Generates the final clinician-readable diagnostic report.

    The report includes:
      1. Header with timestamp and case ID
      2. Classification result with confidence metrics
      3. Grad-CAM heatmap reference
      4. Clinical reasoning (from Reasoning Agent)
      5. Verification status (from Verifier Agent)
      6. Retrieved evidence citations
      7. Risk level and recommended next steps
      8. Agent pipeline trace (for auditability)

    Returns:
        Updated state fields: final_report, agent_trace
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    prediction = state.get("prediction")
    image_path = state.get("image_path", "Unknown")

    # ── Build the report ─────────────────────────────────────────────────
    lines = []

    # ━━━ HEADER ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    lines.append("╔══════════════════════════════════════════════════════════════╗")
    lines.append("║      🫁 LUNG CANCER CT SCAN — RESEARCH REVIEW              ║")
    lines.append("║      Agentic RAG-Based Classification System               ║")
    lines.append("╚══════════════════════════════════════════════════════════════╝")
    lines.append("")
    lines.append(f"📅 Report Generated: {timestamp}")
    lines.append(f"📁 Input Image:      {Path(image_path).name}")
    lines.append(f"🆔 Case ID:          CASE-{datetime.now().strftime('%Y%m%d%H%M%S')}")
    lines.append("")

    # ━━━ CLASSIFICATION RESULT ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    lines.append("═" * 62)
    lines.append("  📊 CLASSIFICATION RESULT")
    lines.append("═" * 62)

    if prediction:
        label      = prediction.get("predicted_label", "Unknown")
        confidence = prediction.get("confidence", 0.0)
        entropy    = prediction.get("entropy", 0.0)
        margin     = prediction.get("margin", 0.0)
        probs      = prediction.get("probabilities", {})

        lines.append(interpret_result(state))
        lines.append("  References explain the label and cannot confirm the classification.")
        lines.append(f"  Confidence:           {confidence:.1%}")
        lines.append(f"  Entropy:              {entropy:.4f}")
        lines.append(f"  Top-2 Margin:         {margin:.4f}")
        lines.append("")
        lines.append("  Class scores:")
        for cls, prob in sorted(probs.items(), key=lambda x: x[1], reverse=True):
            indicator = " ◄ PREDICTED" if prob == confidence else ""
            lines.append(f"    {cls:30s} {prob:7.1%}{indicator}")
    else:
        lines.append("  ❌ Classification failed — no prediction available")

    lines.append("")

    # ━━━ MODEL UNCERTAINTY ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    lines.append("═" * 62)
    lines.append("  ⚖️ MODEL UNCERTAINTY")
    lines.append("═" * 62)

    risk_level = state.get("risk_level", "unknown")
    escalation = state.get("needs_escalation", False)
    esc_reason = state.get("escalation_reason", "")

    risk_icons = {
        "low": "🟢", "medium": "🟡", "high": "🟠", "critical": "🔴"
    }
    icon = risk_icons.get(risk_level, "⚪")
    lines.append(f"  Uncertainty:           {icon} {risk_level.upper()}")
    lines.append(f"  Uncertainty flag:      {'YES ⚠️' if escalation else 'No'}")
    if esc_reason:
        lines.append(f"  Reason:               {esc_reason}")

    lines.append("")

    # ━━━ GRAD-CAM ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    gradcam_path = state.get("grad_cam_path")
    if gradcam_path:
        lines.append("═" * 62)
        lines.append("  🔥 EXPLAINABILITY (Grad-CAM)")
        lines.append("═" * 62)
        lines.append("  Heat shows what influenced the score. It does not outline a tumor.")
        lines.append("")

    # ━━━ REFERENCE BACKGROUND ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    reasoning = state.get("clinical_reasoning", "")
    if reasoning:
        lines.append("═" * 62)
        lines.append("  💡 REFERENCE BACKGROUND")
        lines.append("═" * 62)
        # Indent the reasoning text
        for line in reasoning.split("\n"):
            lines.append(f"  {line}")
        lines.append("")

    # ━━━ VERIFICATION ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    verification = state.get("verification_result")
    verification_notes = state.get("verification_notes", "")
    if verification is not None:
        lines.append("═" * 62)
        lines.append("  ✅ EVIDENCE CHECK")
        lines.append("═" * 62)
        status = "PASSED ✅" if verification else "ISSUES FOUND ⚠️"
        lines.append(f"  Verification: {status}")
        lines.append(f"  Details:      {verification_notes}")
        lines.append("")

    # ━━━ EVIDENCE CITATIONS ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    evidence = state.get("retrieved_evidence", [])
    if evidence:
        lines.append("═" * 62)
        lines.append("  📚 EVIDENCE CITATIONS")
        lines.append("═" * 62)
        for i, e in enumerate(evidence, 1):
            lines.append(f"  [{i}] {source_name(e)}")
            lines.append(f"      {e['url']}")
            for fact in state.get("reference_facts", []):
                if fact["citation"] == i:
                    lines.append(f"      {fact['quote']}")
            lines.append("")

    # ━━━ AGENT PIPELINE TRACE ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    trace = state.get("agent_trace", [])
    if trace:
        lines.append("═" * 62)
        lines.append("  🔄 AGENT PIPELINE TRACE")
        lines.append("═" * 62)
        for entry in trace:
            agent = entry.get("agent", "?")
            status = entry.get("status", "?")
            lines.append(f"  [{agent:20s}] → {status}")
        lines.append("")

    # ━━━ DISCLAIMER ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    lines.append("═" * 62)
    lines.append("  ⚕️ IMPORTANT DISCLAIMER")
    lines.append("═" * 62)
    lines.append("  This report is generated by an AI system for research")
    lines.append("  purposes only. It is NOT a substitute for professional")
    lines.append("  medical diagnosis. All findings must be reviewed and")
    lines.append("  confirmed by a qualified radiologist or oncologist.")
    lines.append("")
    lines.append("╔══════════════════════════════════════════════════════════════╗")
    lines.append("║                    END OF REPORT                           ║")
    lines.append("╚══════════════════════════════════════════════════════════════╝")

    # ── Combine into final report ────────────────────────────────────────
    final_report = "\n".join(lines)

    # ── Save report to file ──────────────────────────────────────────────
    image_stem = Path(image_path).stem.replace(" ", "_")
    report_filename = f"report_{image_stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}.txt"
    report_path = OUTPUT_DIR / "reports" / report_filename
    report_path.write_text(final_report, encoding="utf-8")

    return {
        "final_report": final_report,
        "agent_trace": [{
            "agent": "report",
            "status": "COMPLETED",
            "report_saved_to": str(report_path),
            "report_length": len(final_report),
        }],
    }


def classification_report(state):
    """Keep browser reports in memory, including only checked citations."""
    interpretation = interpret_result(state)
    lines = ["Lung CT classification | Educational use only", interpretation,
             state["escalation_reason"], ""]
    if state.get("dicom_input"):
        lines.append("Experimental DICOM conversion outside the Kaggle evaluation.")
    for name, score in state["prediction"]["probabilities"].items():
        lines.append(f"{name} {score:.2%}")
    lines.extend(["", state["clinical_reasoning"]])
    for fact in state.get("reference_facts", []):
        doc = state["retrieved_evidence"][fact["citation"] - 1]
        lines.extend([f'[{fact["citation"]}] {source_name(doc)}', doc["url"]])
    if state.get("verification_result"):
        lines.append(state["verification_notes"])
    return dict(final_report="\n".join(lines), interpretation=interpretation,
                agent_trace=[{"agent": "report", "status": "Ready"}])
