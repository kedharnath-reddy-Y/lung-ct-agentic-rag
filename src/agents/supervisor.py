"""Groq chooses the next permitted workflow step using workflow metadata only."""
import os
from typing import Literal

from pydantic import BaseModel

from src.agents.agent_0_state import DiagnosticState


class Decision(BaseModel):
    action: Literal["summarize", "quote", "retrieve_again", "withhold", "retry_agent", "stop",
                    "audit_overlays", "uncertainty_gate", "audit_report", "report"]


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
    if stage.startswith(("V5 ", "Classification ")):
        prompt = f"""You supervise a seven-agent workflow. Select exactly one permitted
action. Return JSON with one key "action". You have operational metadata only.
{stage}. Evidence available: {bool(matches)}. Allowed actions: {', '.join(allowed)}.
Use audit_overlays to check image integrity before the mandatory uncertainty_gate,
or uncertainty_gate directly for a routine run. Use audit_report to cross-check
the final report and citations locally, or report for standard checks.
Prefer extra checks after retries or if evidence was withheld.
Prefer retry_agent for a temporary failure or incomplete report. Stop if retrying is unsafe.
Prefer retrieve_again for a failed or empty search, summarize for available
evidence, quote for a failed summary, and withhold if evidence is exhausted.
Never infer a scan result or generate medical content."""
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

    action, mode, issue = select_action(stage, matches, allowed)
    return {
        "action": action,
        "retry": action == "quote" and stage == "verification failed",
        "agent_trace": [{"agent": "supervisor", "status": mode,
                         "reason": f"{stage} → {action}" + (f" · {issue}" if issue else "")}],
    }


def select_action(stage, matches, allowed):
    """Allow only actions the graph can safely execute. First option is the local default."""
    mode = "local fallback"
    issue = "Groq key missing" if not os.getenv("GROQ_API_KEY") else "Groq model missing"
    action = allowed[0]
    if os.getenv("GROQ_API_KEY") and os.getenv("RAG_MODEL"):
        try:
            proposed = choose_action(stage, matches, allowed)
            if proposed in allowed:
                action = proposed
                mode = "Groq"
                issue = ""
            else:
                issue = "Action outside allowed choices"
        except Exception as exc:
            # Use fixed descriptions only. Provider messages can contain credentials.
            issue = {400: "Bad request or unsupported model", 401: "Groq authentication failed",
                     403: "Groq access denied", 404: "Groq model unavailable",
                     429: "Groq rate limit"}.get(getattr(exc, "status_code", None),
                                                "Groq connection or response error")
    return action, mode, issue
