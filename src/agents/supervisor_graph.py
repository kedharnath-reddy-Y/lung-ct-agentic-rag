from langgraph.graph import StateGraph, END

from src.agents.supervisor import supervisor_agent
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
    return "classifier" if state.get("is_valid_image") else END


def route_after_uncertainty(state: DiagnosticState) -> str:
    # Even uncertain predictions can retrieve general background for review.
    return "retrieval" if state.get("prediction") else "report"


def after_retrieval(state):
    if state.get("retrieved_evidence"):
        return "supervisor"
    if state.get("action") == "retrieve_again" or state["agent_trace"][-1]["status"] == "INDEX_ERROR":
        return "verifier"
    return "supervisor"


def after_verification(state):
    if state.get("retrieved_evidence") and not state["verification_result"] and state.get("action") == "summarize":
        return "supervisor"
    return "done"


def add_reference_steps(graph, finish):
    graph.add_node("retrieval", retrieval_agent)
    graph.add_node("supervisor", supervisor_agent)
    graph.add_node("reasoning", reasoning_agent)
    graph.add_node("verifier", verifier_agent)
    graph.add_conditional_edges("retrieval", after_retrieval,
                                {"supervisor": "supervisor", "verifier": "verifier"})
    graph.add_conditional_edges("supervisor", lambda state: state["action"], {
        "summarize": "reasoning", "quote": "reasoning",
        "retrieve_again": "retrieval", "withhold": "verifier",
    })
    graph.add_edge("reasoning", "verifier")
    graph.add_conditional_edges("verifier", after_verification,
                                {"supervisor": "supervisor", "done": finish})


def build_reference_graph():
    graph = StateGraph(DiagnosticState)
    add_reference_steps(graph, END)
    graph.set_entry_point("retrieval")
    return graph.compile()


reference_pipeline = build_reference_graph()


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
    add_reference_steps(graph, "report")
    graph.add_node("report",           report_agent)           # Agent 7

    # ── Set the entry point ──────────────────────────────────────────────
    graph.set_entry_point("preprocessing")

    # ── Add edges (the pipeline flow) ────────────────────────────────────

    # Preprocessing → (conditional) → Classifier or stop
    graph.add_conditional_edges(
        "preprocessing",
        route_after_preprocessing,
        {
            "classifier": "classifier",
            END: END,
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
