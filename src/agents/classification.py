"""Connect the four-class workers to the supervisor."""
from src.config import MARGIN_THRESHOLD
from src.agents.agent_0_state import State, Upload
from src.agents.agent_1_prep import preprocess
from src.agents.agent_2_classifier import classify
from src.agents.agent_3_uncertainty import uncertainty_gate_agent
from src.agents.agent_7_report import classification_report
from src.agents.global_supervisor import build_supervised_graph


def check(state):
    result = uncertainty_gate_agent(state)
    result["topic"] = state["prediction"]["predicted_label"]
    if result["risk_level"] == "critical":
        result["escalation_reason"] = ("No class reached 50%. The model cannot choose a reliable label. "
                                       "A specialist should review the full scan.")
    elif result["needs_escalation"]:
        margin = state["prediction"]["margin"]
        reason = (f"The top two scores are only {100 * margin:.1f} percentage points apart."
                  if margin < MARGIN_THRESHOLD else "The scores are spread across several classes.")
        result["escalation_reason"] = f"{reason} This result is inconclusive. A specialist should review the full scan."
    else:
        result["escalation_reason"] = "The model can still make mistakes. A specialist must review the full scan."
    return result


def build_graph():
    return build_supervised_graph(State, Upload, preprocess, classify, check, classification_report)
