"""Look up reviewed evidence for the supervisor's selected route."""
from src.agents.agent_0_state import ReviewState
from src.rag import class_reference


def retrieval_agent(state: ReviewState) -> dict:
    label = class_reference.topic(state)
    query = "screening limitations" if label == "screening" else label.replace(".", " ")
    retry = state.get("action") == "retrieve_again"
    try:
        evidence = class_reference.retrieve(label, retry)
        status = "COMPLETED" if evidence else "NO_EVIDENCE"
    except (OSError, ValueError, KeyError, RuntimeError):
        evidence = []
        status = "INDEX_ERROR"

    return {
        "retrieved_evidence": evidence,
        "agent_trace": [{"agent": "retrieval", "status": status,
                         "query": query, "attempts": 2 if retry else 1, "matches": len(evidence)}],
    }
