"""Groq chooses the next evidence step using workflow metadata only."""
import os
from typing import Literal

from pydantic import BaseModel

from src.agents.agent_0_state import DiagnosticState


class Decision(BaseModel):
    action: Literal["summarize", "quote", "retrieve_again", "withhold"]


def choose_action(stage, matches, allowed):
    from langchain_openai import ChatOpenAI

    model = ChatOpenAI(model=os.environ["RAG_MODEL"], api_key=os.environ["GROQ_API_KEY"],
                       base_url="https://api.groq.com/openai/v1", temperature=0,
                       timeout=12, max_retries=0)
    prompt = f"""You supervise a reference lookup. Return JSON with one key "action".
Stage: {stage}. Matching passages: {matches}. Allowed actions: {', '.join(allowed)}.
Prefer summarize for relevant evidence, quote for weak evidence or a failed
summary check, retrieve_again for a missed lookup, and withhold when exhausted.
Every summary and quote will be independently checked."""
    return model.with_structured_output(Decision, method="json_mode").invoke(prompt).action


def supervisor_agent(state: DiagnosticState):
    matches = len(state.get("retrieved_evidence") or [])
    stage = "retrieved"
    if state.get("verification_result") is False:
        stage = "verification failed"
        allowed = ["quote", "withhold"]
    elif matches:
        allowed = ["summarize", "quote"]
    else:
        stage = "no matches"
        allowed = ["retrieve_again", "withhold"]

    mode = "local fallback"
    action = allowed[0]
    if os.getenv("GROQ_API_KEY") and os.getenv("RAG_MODEL"):
        try:
            proposed = choose_action(stage, matches, allowed)
            if proposed in allowed:
                action = proposed
                mode = "Groq"
        except Exception:
            # Never include provider errors, credentials or case data in reports.
            mode = "local fallback"
    return {
        "action": action,
        "retry": action == "quote" and stage == "verification failed",
        "agent_trace": [{"agent": "supervisor", "status": mode,
                         "reason": f"{stage} → {action}"}],
    }
