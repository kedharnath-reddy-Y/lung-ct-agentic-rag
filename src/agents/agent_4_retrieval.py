from src.agents.agent_0_state import DiagnosticState
from src.config import CLASSES
from src.rag.search import search


def retrieval_agent(state: DiagnosticState) -> dict:
    prediction = state.get("prediction") or {}
    label = prediction.get("predicted_class", "")
    query = label.replace(".", " ") if label in CLASSES else ""
    if label == "normal":
        query = "false-negative screening test results normal"

    try:
        phrase = "false-negative" if label == "normal" else query
        evidence = [doc for doc in search(query) if phrase in doc["source"].lower()]
        status = "COMPLETED" if evidence else "NO_EVIDENCE"
    except (OSError, ValueError, KeyError):
        evidence = []
        status = "INDEX_ERROR"

    return {
        "retrieved_evidence": evidence,
        "agent_trace": [{"agent": "retrieval", "status": status,
                         "query": query, "matches": len(evidence)}],
    }
