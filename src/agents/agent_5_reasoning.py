import json
import re

from pydantic import BaseModel

from src.agents.agent_0_state import ReviewState
from src.rag.build import CORPUS
from src.rag.explanations import explain


SUMMARIES = CORPUS.with_name("summaries.json")


class Explanation(BaseModel):
    summary: str
    citation: int
    quote: str


def excerpt(text):
    # NCI definitions follow a shared introduction ending in a colon.
    sentences = re.split(r"(?<=\.)\s+|:\s+", text)
    return next((s for s in sentences if "is a type of lung cancer" in s),
                next((s for s in sentences if len(s) >= 30 and s.endswith(".")), text))


def cached_answer(doc):
    try:
        saved = json.loads(SUMMARIES.read_text(encoding="utf-8"))[doc["text"]]
        return Explanation(**saved, citation=1).model_dump()
    except (OSError, KeyError, TypeError, ValueError):
        return None


def explain_scores(state):
    """Explain the score gap locally. Keep model output separate from medical facts."""
    prediction = state["prediction"]
    ranked = sorted(prediction["probabilities"].items(), key=lambda item: -item[1])
    (first, top), (second, runner_up) = ranked[:2]
    if state.get("route") == "screening_context":
        return (f"The two leading scores were {top:.1%} and {runner_up:.1%}. "
                "The model is uncertain, so only general screening limits are shown.")
    return (f"{first} scored {top:.1%}, followed by {second} at {runner_up:.1%}. "
            "The scores compare four image labels and cannot confirm a diagnosis.")


def reasoning_agent(state: ReviewState) -> dict:
    evidence = state.get("retrieved_evidence") or []
    explanation = None
    mode = "no evidence"
    if evidence:
        quote_only = state.get("action") == "quote" or state.get("retry")
        mode = "Source excerpt"
        if not quote_only:
            explanation = cached_answer(evidence[0])
            if explanation:
                mode = "Saved plain-language summary"
        if not explanation:
            explanation = {"summary": "", "citation": 1, "quote": excerpt(evidence[0]["text"])}

    if explanation and state.get("classification") and state.get("route"):
        explanation["score_note"] = explain_scores(state)
        if state["route"] == "class_context" and not state.get("retry"):
            guide = explain(state["prediction"]["predicted_class"], evidence)
            if guide:
                explanation["guide"] = guide
                mode = "Groq · public sources"
            else:
                mode = "Local references · Groq explanation unavailable"
    return {
        "explanation": explanation,
        "agent_trace": [{"agent": "reasoning", "status": "COMPLETED" if evidence else "SKIPPED",
                         "mode": mode}],
    }
