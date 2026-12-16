from src.agents.agent_0_state import DiagnosticState


def verifier_agent(state: DiagnosticState) -> dict:
    evidence = state.get("retrieved_evidence") or []
    answer = state.get("explanation") or {}
    citation = answer.get("citation", 0)
    quote = answer.get("quote", "").strip()
    valid = 1 <= citation <= len(evidence) and len(quote) >= 30
    if valid:
        valid = " ".join(quote.split()) in " ".join(evidence[citation - 1]["text"].split())

    if valid:
        notes = "Exact quote matched the cited passage."
        reasoning = f'[{citation}] “{quote}”'
        if answer.get("summary"):
            reasoning = f"AI summary (unverified): {answer['summary']}\n{reasoning}"
    else:
        notes = "No supporting passage." if not evidence else "Citation or quote mismatch."
        reasoning = "Explanation withheld. Review the source material directly."

    return {
        "clinical_reasoning": reasoning,
        "verification_result": valid,
        "verification_notes": notes,
        "agent_trace": [{"agent": "verifier", "status": "PASSED" if valid else "ISSUES_FOUND"}],
    }
