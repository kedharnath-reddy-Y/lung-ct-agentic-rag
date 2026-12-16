import numpy as np

from src.agents.agent_0_state import DiagnosticState
from src.rag.models import CACHE, run


def supported(quote, summary):
    if not (CACHE / "verify/model_quantized.onnx").exists():
        return False
    logits, _ = run("verify", [(quote, summary)])
    weights = np.exp(logits[0] - logits.max())
    # DeBERTa labels: contradiction, entailment, neutral.
    return bool(weights[1] / weights.sum() >= 0.80)


def verifier_agent(state: DiagnosticState) -> dict:
    evidence = state.get("retrieved_evidence") or []
    answer = state.get("explanation") or {}
    citation = answer.get("citation", 0)
    quote = answer.get("quote", "").strip()
    summary = answer.get("summary", "").strip()
    valid = 1 <= citation <= len(evidence) and len(quote) >= 30
    if valid:
        valid = " ".join(quote.split()) in " ".join(evidence[citation - 1]["text"].split())

    notes = "No supporting passage." if not evidence else "Citation or quote mismatch."
    if valid and summary:
        valid = supported(quote, summary)
        notes = "Summary failed the support check."
    reasoning = "Explanation withheld. Review the source material directly."
    if valid:
        notes = "Exact quote matched the cited passage."
        reasoning = f'[{citation}] “{quote}”'
        if summary:
            notes += " Automated summary support check passed."
            reasoning = f"AI summary [{citation}]: {summary}\n{reasoning}"
        elif state.get("retry"):
            notes += " Showing source text after a failed verification."

    return {
        "clinical_reasoning": reasoning,
        "verification_result": valid,
        "verification_notes": notes,
        "agent_trace": [{"agent": "verifier", "status": "PASSED" if valid else "ISSUES_FOUND",
                         "reason": notes}],
    }
