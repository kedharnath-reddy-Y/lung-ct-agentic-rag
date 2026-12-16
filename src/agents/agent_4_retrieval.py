from src.agents.agent_0_state import DiagnosticState
from src.config import CLASSES
from src.rag.search import search


def retrieval_agent(state: DiagnosticState) -> dict:
    prediction = state.get("prediction") or {}
    label = prediction.get("predicted_class", "")
    query = label.replace(".", " ") if label in CLASSES else ""
    if label == "normal":
        query = "false-negative screening test results normal"

    section = "false-negative" if label == "normal" else query
    if not prediction:
        query = state.get("topic", "")
    retry = state.get("action") == "retrieve_again"
    try:
        if retry and section:
            # A source may discuss the subtype under a more general heading.
            evidence = [doc for doc in search(query, limit=8)
                        if section in doc["text"].lower()][:3]
        elif retry:
            evidence = search(query, broaden=True)
        else:
            evidence = search(query, section=section)
        status = "COMPLETED" if evidence else "NO_EVIDENCE"
    except (OSError, ValueError, KeyError, RuntimeError):
        evidence = []
        status = "INDEX_ERROR"

    return {
        "retrieved_evidence": evidence,
        "agent_trace": [{"agent": "retrieval", "status": status,
                         "query": query, "attempts": 2 if retry else 1, "matches": len(evidence)}],
    }
