"""One dispatch point for seven workers. No scan content leaves this graph."""
from io import BytesIO
from math import isfinite

from PIL import Image
from langgraph.graph import END, StateGraph

from src.agents.agent_4_retrieval import retrieval_agent
from src.agents.agent_5_reasoning import reasoning_agent
from src.agents.agent_6_verifier import verifier_agent
from src.agents.supervisor import select_action


def run_worker(name, worker):
    """Return control even on failure. Never pass raw exceptions to the UI or Groq."""
    def run(state):
        attempts = dict(state.get("attempts", {}))
        attempts[name] = attempts.get(name, 0) + 1
        failure = ""
        try:
            result = worker(state)
        except (TimeoutError, ConnectionError, InterruptedError):
            failure = "temporary failure"
        except (OSError, RuntimeError, ValueError, ArithmeticError):
            failure = "worker error"
        if failure:
            result = {"agent_trace": [{"agent": name, "status": "Failed",
                                       "reason": failure}]}
            if name == "reasoning":
                result["agent_trace"][0]["mode"] = "Unavailable"
        return dict(result, last_worker=name, attempts=attempts, failure=failure)
    return run


def overlays_intact(state):
    # Check file integrity and geometry locally. This cannot validate tumor location.
    try:
        for name, data in state["views"].items():
            with Image.open(BytesIO(data), formats=["PNG"]) as image:
                scale = 2 if name in ("Mask", "Combined") else 1
                if image.size != tuple(scale * n for n in state["image"].shape[:2][::-1]):
                    return False
                image.verify()
    except (OSError, ValueError, SyntaxError):
        return False
    return True


def report_complete(state):
    text = state.get("final_report") or ""
    if not state.get("interpretation") or state["interpretation"] not in text:
        return False
    if state["escalation_reason"] not in text or state["clinical_reasoning"] not in text:
        return False
    if state.get("audit_report"):
        p = state["prediction"]
        if p.get("model") == "ResNet50":
            if not all(f"{name} {score:.2%}" in text for name, score in p["probabilities"].items()):
                return False
        elif f"Slice score {p['score']:.3f}  |  Cutoff {p['cutoff']:.2f}" not in text:
            return False
        for fact in state["reference_facts"]:
            source = state["retrieved_evidence"][fact["citation"] - 1]
            if source["url"] not in text or fact["text"] not in text:
                return False
    return True


def options(state):
    """Return the operational event and its allowed actions in fallback order."""
    last = state.get("last_worker")
    counts = state.get("attempts", {})
    if not last:
        return "start", ["preprocessing"]
    failure = state["failure"]
    if failure:
        recovery = "withhold" if last in ("retrieval", "reasoning") else "stop"
        if failure == "temporary failure" and counts[last] < 2:
            return failure, ["retry_agent", recovery]
        return failure, [recovery]
    if last == "preprocessing":
        if not state.get("is_valid_image"):
            return "input rejected", ["stop"]
        return "input accepted", ["classifier"]
    if last == "classifier":
        pred = state.get("prediction") or {}
        if state.get("classification"):
            from src.config import CLASSES, CLASS_DISPLAY_NAMES
            scores = pred.get("probabilities", {})
            label = pred.get("predicted_class")
            if (label not in CLASSES or set(scores) != set(CLASS_DISPLAY_NAMES.values())
                    or not all(isfinite(v) and 0 <= v <= 1 for v in scores.values())
                    or abs(sum(scores.values()) - 1) > 1e-5
                    or CLASS_DISPLAY_NAMES[label] != pred.get("predicted_label")
                    or scores[CLASS_DISPLAY_NAMES[label]] != max(scores.values())
                    or pred.get("confidence") != max(scores.values())
                    or set(state.get("views", {})) != {"Original", "Grad-CAM"}):
                return "incomplete classification", ["stop"]
            return "four scores checked", ["audit_overlays", "uncertainty_gate"]
        if (not all(isfinite(pred.get(k, float("nan"))) for k in ("score", "low", "high"))
                or set(state.get("views", {})) != {"Original", "Grad-CAM", "Mask", "Combined"}):
            return "incomplete prediction", ["stop"]
        return "prediction complete", ["audit_overlays", "uncertainty_gate"]
    if last == "uncertainty_gate":
        if state.get("needs_escalation") is None or not state.get("topic"):
            return "missing consistency check", ["stop"]
        return "consistency checked", ["retrieval"]
    if last == "retrieval":
        if state.get("retrieved_evidence"):
            return "passages retrieved", ["summarize", "quote"]
        if counts[last] < 2:
            return "no usable passages", ["retrieve_again", "withhold"]
        return "search exhausted", ["withhold"]
    if last == "reasoning":
        return "check explanation", ["verifier"]
    if last == "verifier":
        if state.get("verification_result"):
            return "evidence verified", ["audit_report", "report"]
        if state.get("action") == "summarize" and counts["reasoning"] < 2:
            return "summary rejected", ["quote", "withhold"]
        return "no verified explanation", ["audit_report", "report"]
    if last == "report" and report_complete(state):
        return "report complete", ["finish"]
    if last == "report" and counts[last] < 2:
        return "incomplete report", ["retry_agent", "stop"]
    return "invalid workflow state", ["stop"]


def global_supervisor(state):
    last = state.get("last_worker", "start")
    event, allowed = options(state)
    action, mode, issue = allowed[0], "Required step", ""
    if len(allowed) > 1:
        # Only internal worker names, counts and fixed events. Never serialize state.
        progress = ", ".join(f"{k} x{n}" for k, n in state["attempts"].items())
        task = "Classification" if state.get("classification") else "V5"
        metadata = f"{task} workflow: {progress}. Last worker: {last}. Event: {event}"
        # The optional context paragraph depends on the class. Only signal availability.
        available = int(bool(state.get("retrieved_evidence")))
        action, mode, issue = select_action(metadata, available, allowed)

    if (action == "audit_overlays" or (state.get("classification") and action == "uncertainty_gate")) and not overlays_intact(state):
        event, action = "invalid overlay", "stop"
    target = {"audit_overlays": "uncertainty_gate", "audit_report": "report",
              "retry_agent": last, "retrieve_again": "retrieval",
              "summarize": "reasoning", "quote": "reasoning", "withhold": "verifier",
              "stop": END, "finish": END}.get(action, action)
    decision = dict(after=last, event=event, allowed=allowed, action=action, mode=mode, target=target)
    update = dict(next_worker=target, decisions=state.get("decisions", []) + [decision])
    if action in ("retrieve_again", "summarize", "quote", "withhold"):
        update.update(action=action, retry=action == "quote" and last == "verifier")
    if action == "stop":
        update.update(error=state.get("error") or f"Unable to complete {last}. Please try again.",
                      dicom=b"", export_bytes=b"")
        if state.get("prediction"):
            update.update(prediction=None, views={}, final_report="", interpretation="")
    if action in ("audit_report", "report"):
        update["audit_report"] = action == "audit_report"
    if target == "report" and not state.get("verification_result"):
        update.update(reference_facts=[], explanation={},
                      clinical_reasoning="No verified explanation is available for this topic.")
    # The existing UI expects the report to be the last worker entry.
    if action != "finish":
        reason = f"{last} · {event} → {action}" + (f" · {issue}" if issue else "")
        update["agent_trace"] = [{"agent": "supervisor", "status": mode, "reason": reason}]
    return update


def build_supervised_graph(schema, inputs, preprocess, classify, check, report):
    workers = {"preprocessing": preprocess, "classifier": classify, "uncertainty_gate": check,
               "retrieval": retrieval_agent, "reasoning": reasoning_agent,
               "verifier": verifier_agent, "report": report}
    graph = StateGraph(schema, input_schema=inputs)
    graph.add_node("supervisor", global_supervisor)
    graph.set_entry_point("supervisor")
    for name, worker in workers.items():
        graph.add_node(name, run_worker(name, worker))
        graph.add_edge(name, "supervisor")
    graph.add_conditional_edges("supervisor", lambda state: state["next_worker"], [*workers, END])
    # At most two attempts per worker, plus verifier passes for quote/withhold.
    return graph.compile().with_config(recursion_limit=40)
