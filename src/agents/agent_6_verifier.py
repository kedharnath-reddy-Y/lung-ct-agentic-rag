import re

import numpy as np

from src.agents.agent_0_state import ReviewState
from src.rag.models import CACHE, run


def supported(quote, summary):
    if not (CACHE / "verify/model_quantized.onnx").exists():
        return False
    try:
        logits, _ = run("verify", [(quote, summary)])
    except Exception:
        # An unavailable local model must never approve a paraphrase.
        return False
    weights = np.exp(logits[0] - logits.max())
    # DeBERTa labels: contradiction, entailment, neutral.
    return bool(weights[1] / weights.sum() >= 0.80)


def verifier_agent(state: ReviewState) -> dict:
    evidence = state.get("retrieved_evidence") or []
    answer = {} if state.get("action") == "withhold" else state.get("explanation") or {}
    if not isinstance(answer, dict):
        answer = {}
    citation = answer.get("citation", 0)
    if type(citation) is not int or not all(isinstance(answer.get(k, ""), str) for k in ("quote", "summary")):
        answer, citation = {}, 0
    quote = answer.get("quote", "").strip()
    summary = answer.get("summary", "").strip()
    valid = 1 <= citation <= len(evidence) and len(quote) >= 30
    if valid:
        valid = " ".join(quote.split()) in " ".join(evidence[citation - 1]["text"].split())

    notes = "No supporting passage." if not evidence else "Citation or quote mismatch."
    if valid and state.get("classification"):
        from src.rag.class_reference import supports, context_facts
        valid = citation == 1 and supports(state, evidence[0], quote, summary)
        if state.get("route"):
            from src.agents.agent_5_reasoning import explain_scores
            valid = valid and answer.get("score_note") == explain_scores(state)
        notes = "Class, score or source mismatch."
    elif valid and summary:
        valid = supported(quote, summary)
        notes = "Summary failed the support check."
    facts = []
    if valid:
        notes = "Source wording matched."
        if summary:
            notes += " Saved summary matched." if state.get("classification") else " Automated support check passed."
        title = "What the label means" if state.get("prediction") else "Short answer"
        if state.get("classification") and state["prediction"]["predicted_class"] == "normal":
            title = "Why a normal result has limits"
        if state.get("route") == "screening_context":
            title = "Why screening has limits"
        if (state.get("prediction") or {}).get("model") == "V5":
            title = ("Why screening can raise a false alarm" if state["prediction"]["flagged"]
                     else "Why screening can miss cancer")
        facts.append({"title": title,
                      "text": summary or quote, "citation": citation, "quote": quote})
        if state.get("classification"):
            facts.extend(context_facts(state, evidence))
            if state.get("route") != "screening_context" and not any(
                evidence[f["citation"] - 1].get("kind") == "guideline" for f in facts
            ):
                notes = "Only educational background is available. No matching guideline was verified."
        elif state.get("prediction") and len(evidence) > 1:
            sentence = next((s for s in re.split(r"(?<=\.)\s+", evidence[1]["text"])
                             if "checked under the microscope for signs of cancer" in s
                             and "needle" in s and "tissue" in s), None)
            if sentence:
                facts.append({"title": "How a needle biopsy checks for cancer",
                              "text": sentence, "citation": 2, "quote": sentence})

    reasoning = "\n".join(f"{f['title']} [{f['citation']}] — {f['text']}" for f in facts)
    return {
        "reference_facts": facts,
        "clinical_reasoning": reasoning or "No verified explanation is available for this topic.",
        "verification_result": valid,
        "verification_notes": notes,
        "agent_trace": [{"agent": "verifier", "status": "PASSED" if valid else "ISSUES_FOUND",
                         "reason": notes}],
    }
