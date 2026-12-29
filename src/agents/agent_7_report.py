from src.rag.presentation import interpret_result, source_name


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
        if (state.get("explanation") or {}).get("guide"):
            lines.append(fact["text"])
        lines.extend([f'[{fact["citation"]}] {source_name(doc)}', doc["url"]])
    if state.get("verification_result"):
        lines.append(state["verification_notes"])
    return dict(final_report="\n".join(lines), interpretation=interpretation,
                agent_trace=[{"agent": "report", "status": "Ready"}])
