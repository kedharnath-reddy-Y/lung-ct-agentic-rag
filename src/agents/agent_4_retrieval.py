import re

from src.agents.agent_0_state import ReviewState
from src.config import CLASSES
from src.rag.search import search


def definition_topic(topic):
    term = re.sub(r"^(?:what is|define|explain) (?:a |an )?", "", topic.lower().strip()).rstrip(" ?.")
    return next((label for label in CLASSES if term == label.replace(".", " ")), None)


def patient_passages(label):
    # Filter on the body. NCI groups all three definitions under one heading.
    term = label.replace(".", " ")
    normal = label == "normal"
    query = "false-negative screening test results normal" if normal else term + " is a type of lung cancer"
    docs = search(query, patient_phrase="false-negative" if normal else query, limit=1)
    if docs and not normal:
        docs += search("needle biopsy tissue microscope signs of cancer",
                       patient_phrase="checked under the microscope for signs of cancer", limit=1)
    return docs


def retrieval_agent(state: ReviewState) -> dict:
    prediction = state.get("prediction") or {}
    query = state.get("topic") or ""
    screening = query in {"false-positive screening results", "false-negative screening results"}
    label = prediction.get("predicted_class") if prediction else definition_topic(query)
    retry = state.get("action") == "retrieve_again"
    is_slice = prediction.get("model") == "V5"
    if prediction and not is_slice:
        query = label.replace(".", " ") if label in CLASSES else ""
    try:
        if state.get("classification"):
            from src.rag.class_reference import retrieve
            if state.get("route") == "screening_context":
                query = "screening limitations"
                label = "screening"
            evidence = retrieve(label, retry)
        elif screening and (not prediction or is_slice):
            evidence = search(query, patient_phrase=query.split()[0], limit=1)
        elif label in CLASSES and not retry:
            evidence = patient_passages(label)
        elif label in CLASSES:
            term = "false-negative" if label == "normal" else label.replace(".", " ")
            evidence = [doc for doc in search(term, limit=8, broaden=True)
                        if term in doc["text"].lower() and "/hp/" not in doc.get("url", "")][:1]
        else:
            evidence = search(query, broaden=retry) if query else []
        status = "COMPLETED" if evidence else "NO_EVIDENCE"
    except (OSError, ValueError, KeyError, RuntimeError):
        evidence = []
        status = "INDEX_ERROR"

    return {
        "retrieved_evidence": evidence,
        "agent_trace": [{"agent": "retrieval", "status": status,
                         "query": query, "attempts": 2 if retry else 1, "matches": len(evidence)}],
    }
