"""One dispatch point for seven workers. No scan content leaves this graph."""
from io import BytesIO
from math import isfinite

from PIL import Image
from langgraph.graph import END, StateGraph

from src.config import CLASS_DISPLAY_NAMES
from src.agents.agent_4_retrieval import retrieval_agent
from src.agents.agent_5_reasoning import reasoning_agent
from src.agents.agent_6_verifier import verifier_agent
from src.agents.supervisor import select_action


# A worker can only update its own part of the four-class state.
OUTPUTS = {
    "preprocessing": {"classification", "upload", "image", "is_valid_image", "error"},
    "classifier": {"prediction", "views"},
    "uncertainty_gate": {"risk_level", "needs_escalation", "escalation_reason", "topic"},
    "retrieval": {"retrieved_evidence"},
    "reasoning": {"explanation"},
    "verifier": {"reference_facts", "clinical_reasoning", "verification_result", "verification_notes"},
    "report": {"final_report", "interpretation"},
}


def validate_update(name, result, state):
    """Do not let a later worker replace the scores or supervisor decisions."""
    if not isinstance(result, dict) or set(result) - OUTPUTS[name] - {"agent_trace"}:
        raise ValueError("Invalid state update")
    trace = result.get("agent_trace", [])
    if not isinstance(trace, list) or not all(
        isinstance(step, dict) and step.get("agent") == name and isinstance(step.get("status"), str)
        for step in trace
    ):
        raise ValueError("Invalid execution history")
    if name == "preprocessing" and result.get("is_valid_image") is True:
        if result.get("classification") is not True or "image" not in result:
            raise ValueError("Missing CT image")
    if name == "reasoning" and not isinstance(result.get("explanation"), dict):
        raise ValueError("Missing explanation")
    if name == "uncertainty_gate" and not isinstance(result.get("escalation_reason"), str):
        raise ValueError("Missing warning")
    if name == "retrieval":
        docs = result.get("retrieved_evidence")
        if not isinstance(docs, list) or not all(
            isinstance(doc, dict) and isinstance(doc.get("text"), str)
            and isinstance(doc.get("url"), str) for doc in docs
        ):
            raise ValueError("Invalid evidence")
    if name == "verifier" and not isinstance(result.get("verification_result"), bool):
        raise ValueError("Missing verification decision")
    if name == "verifier" and result["verification_result"]:
        facts = result.get("reference_facts")
        if not isinstance(facts, list) or not facts or not isinstance(result.get("clinical_reasoning"), str):
            raise ValueError("Missing verified facts")
        for fact in facts:
            number = fact.get("citation")
            if type(number) is not int or not 1 <= number <= len(state.get("retrieved_evidence", [])):
                raise ValueError("Missing reference")
            if not all(
                isinstance(fact.get(k), str) and fact[k] for k in ("title", "text", "quote")
            ):
                raise ValueError("Invalid verified fact")
            if fact["quote"] not in state["retrieved_evidence"][number - 1]["text"]:
                raise ValueError("Unsupported quote")


def run_worker(name, worker):
    """Return control even on failure. Never pass raw exceptions to the UI or Groq."""
    def run(state):
        attempts = dict(state.get("attempts", {}))
        attempts[name] = attempts.get(name, 0) + 1
        failure = ""
        try:
            result = worker(state)
            if state.get("classification") or "upload" in state:
                validate_update(name, result, state)
        except (TimeoutError, ConnectionError, InterruptedError):
            failure = "temporary failure"
        except Exception:  # Fail closed at the worker boundary without exposing private errors.
            failure = "worker error"
        if failure:
            result = {"agent_trace": [{"agent": name, "status": "Failed",
                                       "reason": failure}]}
            if name == "reasoning":
                result["agent_trace"][0]["mode"] = "Unavailable"
        return dict(result, last_worker=name, attempts=attempts, failure=failure)
    return run


def valid_classification(state):
    """Check the four scores and uncertainty inputs before using them."""
    prediction = state.get("prediction")
    if not isinstance(prediction, dict):
        return False
    scores = prediction.get("probabilities")
    label = prediction.get("predicted_class")
    if not isinstance(scores, dict) or set(scores) != set(CLASS_DISPLAY_NAMES.values()):
        return False
    if not isinstance(label, str) or label not in CLASS_DISPLAY_NAMES:
        return False
    for value in [*scores.values(), prediction.get("confidence"), prediction.get("margin")]:
        if type(value) not in (float, int) or not 0 <= value <= 1:
            return False
    entropy = prediction.get("entropy")
    if type(entropy) not in (float, int) or not isfinite(entropy) or entropy < 0:
        return False
    name = CLASS_DISPLAY_NAMES[label]
    first, second = sorted(scores.values(), reverse=True)[:2]
    return (abs(sum(scores.values()) - 1) <= 1e-5
            and prediction.get("predicted_label") == name
            and scores[name] == first == prediction["confidence"]
            and abs(prediction["margin"] - (first - second)) <= 1e-5
            and isinstance(prediction.get("has_heat"), bool)
            and isinstance(state.get("views"), dict)
            and set(state["views"]) == {"Original", "Grad-CAM"})


def overlays_intact(state):
    # Check file integrity and geometry locally. This cannot validate tumor location.
    try:
        for name, data in state["views"].items():
            with Image.open(BytesIO(data), formats=["PNG"]) as image:
                scale = 2 if name in ("Mask", "Combined") else 1
                if image.size != tuple(scale * n for n in state["image"].shape[:2][::-1]):
                    return False
                image.verify()
    except (OSError, ValueError, SyntaxError, TypeError, KeyError):
        return False
    return True


def report_complete(state):
    text = state.get("final_report")
    if not isinstance(text, str):
        return False
    for field in ("interpretation", "escalation_reason", "clinical_reasoning"):
        value = state.get(field)
        # V5 leaves the warning empty on a routine slice. Four-class reports always include it.
        if field == "escalation_reason" and not state.get("classification") and not state.get("needs_escalation"):
            continue
        if not isinstance(value, str) or not value or value not in text:
            return False
    if state.get("classification") or state.get("audit_report"):
        p = state["prediction"]
        if state.get("classification"):
            lines = text.splitlines()
            if not all(f"{name} {score:.2%}" in lines for name, score in p["probabilities"].items()):
                return False
        else:
            from src.agents.slice_workflow import slice_score_line
            if slice_score_line(p) not in text:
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
        if state.get("classification") and last == "verifier":
            if failure == "temporary failure" and counts[last] < 2:
                return failure, ["retry_agent"]
            return "verification unavailable", ["report"]
        recovery = "withhold" if last in ("retrieval", "reasoning") else "stop"
        if failure == "temporary failure" and counts[last] < 2:
            return failure, ["retry_agent", recovery]
        return failure, [recovery]
    if last == "preprocessing":
        if state.get("is_valid_image") is not True:
            return "input rejected", ["stop"]
        return "input accepted", ["classifier"]
    if last == "classifier":
        if state.get("classification"):
            if not valid_classification(state):
                return "incomplete classification", ["stop"]
            if not overlays_intact(state):
                return "invalid overlay", ["stop"]
            return "scores and images checked", ["uncertainty_gate"]
        from src.agents.slice_workflow import valid_slice_output
        if not valid_slice_output(state):
            return "incomplete prediction", ["stop"]
        return "prediction complete", ["audit_overlays", "uncertainty_gate"]
    if last == "uncertainty_gate":
        if not isinstance(state.get("needs_escalation"), bool) or not state.get("topic"):
            return "missing consistency check", ["stop"]
        if state.get("classification"):
            level = state.get("risk_level")
            if level not in ("low", "medium", "high", "critical"):
                return "missing uncertainty level", ["stop"]
            if state["needs_escalation"] != (level in ("high", "critical")):
                return "inconsistent warning", ["stop"]
            if level == "critical":
                return "no reliable label", ["abstain"]
            if level == "high":
                return "inconclusive scores", ["screening_context"]
            return "class background", ["class_context"]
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
        # Four-class reports always get the full local audit.
        routes = ["report"] if state.get("classification") else ["audit_report", "report"]
        if state.get("verification_result") is True:
            return "evidence verified", routes
        if state.get("action") == "summarize" and counts["reasoning"] < 2:
            return "summary rejected", ["quote", "withhold"]
        return "no verified explanation", routes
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

    if action == "audit_overlays" and not overlays_intact(state):
        event, action = "invalid overlay", "stop"
    target = {"abstain": "report", "screening_context": "retrieval", "class_context": "retrieval",
              "audit_overlays": "uncertainty_gate", "audit_report": "report",
              "retry_agent": last, "retrieve_again": "retrieval",
              "summarize": "reasoning", "quote": "reasoning", "withhold": "verifier",
              "stop": END, "finish": END}.get(action, action)
    decision = dict(after=last, event=event, allowed=allowed, action=action, mode=mode, target=target)
    update = dict(next_worker=target, decisions=state.get("decisions", []) + [decision])
    if last == "uncertainty_gate" and state.get("classification"):
        update["route"] = action
    if action in ("retrieve_again", "summarize", "quote", "withhold"):
        update.update(action=action, retry=action == "quote" and last == "verifier")
    if action == "stop":
        update["error"] = state.get("error") or f"Unable to complete {last}. Please try again."
        if "upload" in state:
            update["upload"] = b""
        else:
            update.update(dicom=b"", export_bytes=b"")
        if state.get("prediction"):
            update.update(prediction=None, views={}, final_report="", interpretation="")
    if not state.get("classification") and action in ("audit_report", "report"):
        update["audit_report"] = action == "audit_report"
    if target == "report" and state.get("verification_result") is not True:
        update.update(reference_facts=[], explanation={}, verification_result=False,
                      clinical_reasoning="No verified explanation is available for this topic.")
    if state.get("route") == "abstain" or action == "abstain":
        update.update(retrieved_evidence=[], clinical_reasoning="Class-specific information was skipped because the scores were too uncertain.")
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
