from langgraph.graph import StateGraph, END

from src.agents.agent_0_state import DiagnosticState
from src.agents.agent_1_prep import preprocessing_agent
from src.agents.agent_2_classifier import classifier_agent
from src.agents.agent_3_uncertainty import uncertainty_gate_agent
from src.agents.agent_4_retrieval import retrieval_agent
from src.agents.agent_5_reasoning import reasoning_agent
from src.agents.agent_6_verifier import verifier_agent
from src.agents.agent_7_report import report_agent


# ─────────────────────────────────────────────────────────────────────────────
# 🚦 CONDITIONAL ROUTING FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────
def route_after_preprocessing(state: DiagnosticState) -> str:
    """
    After preprocessing: proceed to classifier only if image is valid.
    If invalid, skip directly to report (which will show the error).
    """
    if state.get("is_valid_image", False):
        return "classifier"
    else:
        return "report"


def route_after_uncertainty(state: DiagnosticState) -> str:
    # Even uncertain predictions can retrieve general background for review.
    return "retrieval" if state.get("prediction") else "report"


def build_diagnostic_graph() -> StateGraph:
    """
    Constructs the LangGraph StateGraph with all 7 agent nodes
    and conditional routing edges.

    Returns:
        A compiled LangGraph that can be invoked with an initial state.
    """

    # ── Create the graph with our state schema ───────────────────────────
    graph = StateGraph(DiagnosticState)

    # ── Add all 7 agent nodes ────────────────────────────────────────────
    graph.add_node("preprocessing",    preprocessing_agent)   # Agent 1
    graph.add_node("classifier",       classifier_agent)      # Agent 2
    graph.add_node("uncertainty_gate", uncertainty_gate_agent) # Agent 3
    graph.add_node("retrieval",        retrieval_agent)        # Agent 4
    graph.add_node("reasoning",        reasoning_agent)        # Agent 5
    graph.add_node("verifier",         verifier_agent)         # Agent 6
    graph.add_node("report",           report_agent)           # Agent 7

    # ── Set the entry point ──────────────────────────────────────────────
    graph.set_entry_point("preprocessing")

    # ── Add edges (the pipeline flow) ────────────────────────────────────

    # Preprocessing → (conditional) → Classifier or Report
    graph.add_conditional_edges(
        "preprocessing",
        route_after_preprocessing,
        {
            "classifier": "classifier",
            "report": "report",
        },
    )

    # Classifier → Uncertainty Gate (always)
    graph.add_edge("classifier", "uncertainty_gate")

    # Uncertainty Gate → (conditional) → Retrieval or Report
    graph.add_conditional_edges(
        "uncertainty_gate",
        route_after_uncertainty,
        {
            "retrieval": "retrieval",
            "report": "report",
        },
    )

    # Retrieval → Reasoning (always)
    graph.add_edge("retrieval", "reasoning")

    # Reasoning → Verifier (always)
    graph.add_edge("reasoning", "verifier")

    # Verifier → Report (always)
    graph.add_edge("verifier", "report")

    # Report → END (always)
    graph.add_edge("report", END)

    return graph.compile()


# ─────────────────────────────────────────────────────────────────────────────
# 🚀 CONVENIENCE FUNCTION
# ─────────────────────────────────────────────────────────────────────────────

# Build the graph once at module level
diagnostic_pipeline = build_diagnostic_graph()


def run_diagnostic_pipeline(image_path: str) -> DiagnosticState:
    """
    Run the full diagnostic pipeline on a single CT scan image.

    This is the main entry point for the agentic system.

    Args:
        image_path: Path to the CT scan image file.

    Returns:
        The final DiagnosticState with all agent outputs populated.

    Example:
        >>> result = run_diagnostic_pipeline("Data/test/adenocarcinoma/000109.png")
        >>> print(result["final_report"])
    """
    # ── Create initial state ─────────────────────────────────────────────
    initial_state = {
        "image_path": str(image_path),
        "agent_trace": [],  # Will be auto-appended by each agent
    }

    # ── Run the graph ────────────────────────────────────────────────────
    final_state = diagnostic_pipeline.invoke(initial_state)

    return final_state
