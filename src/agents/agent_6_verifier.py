from src.agents.agent_0_state import ReviewState
from src.rag.class_reference import supports, context_facts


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
    if valid:
        valid = citation == 1 and supports(state, evidence[0], quote, summary)
        if state.get("route"):
            from src.agents.agent_5_reasoning import explain_scores
            valid = valid and answer.get("score_note") == explain_scores(state)
        notes = "Class, score or source mismatch."
    facts = []
    if valid:
        notes = "Source wording matched."
        if summary:
            notes += " Saved summary matched."
        title = "What the label means" if state.get("prediction") else "Short answer"
        if state["prediction"]["predicted_class"] == "normal":
            title = "Why a normal result has limits"
        if state.get("route") == "screening_context":
            title = "Why screening has limits"
        facts.append({"title": title,
                      "text": summary or quote, "citation": citation, "quote": quote})
        facts.extend(context_facts(state, evidence))
        if state.get("route") != "screening_context" and not any(
            evidence[f["citation"] - 1].get("kind") == "guideline" for f in facts
        ):
            notes = "Only educational background is available. No matching guideline was verified."

    reasoning = "\n".join(f"{f['title']} [{f['citation']}] — {f['text']}" for f in facts)
    return {
        "reference_facts": facts,
        "clinical_reasoning": reasoning or "No verified explanation is available for this topic.",
        "verification_result": valid,
        "verification_notes": notes,
        "agent_trace": [{"agent": "verifier", "status": "PASSED" if valid else "ISSUES_FOUND",
                         "reason": notes}],
    }
