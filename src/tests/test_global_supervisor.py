"""Exercise real LangGraph routing with controlled model and provider failures."""
import os
import unittest
from unittest.mock import Mock, patch

import numpy as np

# Match the app startup order so PyTorch loads before FAISS on macOS.
from src.agents import slice_workflow as workflow
from src.agents import global_supervisor as hub

QUOTE = "The public reference contains this exact example sentence for testing."
DOC = {"text": QUOTE, "url": "https://example.org/test", "source": "Example"}
WORKERS = ["preprocessing", "classifier", "uncertainty_gate", "retrieval",
           "reasoning", "verifier", "report"]


def prepared(state):
    return dict(image=np.zeros((320, 320), dtype=np.uint8), is_valid_image=True,
                agent_trace=workflow.trace("preprocessing", "Ready", "private details"))


def classified(state):
    pred = dict(score=.9, cutoff=.3, low=.88, high=.91, flagged=True, model="V5",
                mask_pixels=10, mask_cutoff=.34, marker=(3, 4), peak=(3, 4), peak_inside=True)
    views = {k: workflow.png(np.zeros((n, n, 3), np.uint8)) for k, n in
             [("Original", 320), ("Grad-CAM", 320), ("Mask", 640), ("Combined", 640)]}
    return dict(prediction=pred, views=views, agent_trace=workflow.trace("classifier", "Flagged", ""))


def evidence(state):
    return dict(retrieved_evidence=[DOC], agent_trace=workflow.trace("retrieval", "COMPLETED", ""))


@patch.dict(os.environ, {"GROQ_API_KEY": "mock", "RAG_MODEL": "mock"})
class GlobalSupervisor(unittest.TestCase):
    def setUp(self):
        self.choose = self.enterContext(patch("src.agents.supervisor.choose_action"))
        self.choose.side_effect = lambda stage, matches, allowed: allowed[0]

    def invoke(self, classifier=classified, retrieval=evidence, reasoning=hub.reasoning_agent,
               verify=hub.verifier_agent, report=workflow.report, prep=prepared):
        with patch.object(hub, "retrieval_agent", retrieval), patch.object(hub, "reasoning_agent", reasoning), \
                patch.object(hub, "verifier_agent", verify):
            graph = hub.build_supervised_graph(workflow.SliceState, workflow.SliceInput,
                                               prep, classifier, workflow.check_consistency, report)
        # A caller cannot inject a route or pre-approve evidence.
        return graph.invoke({"example": 0, "last_worker": "verifier", "verification_result": True})

    def test_every_worker_returns_to_supervisor_and_metadata_only(self):
        result = self.invoke()
        self.assertEqual([d["after"] for d in result["decisions"]], ["start", *WORKERS])
        self.assertEqual(result["decisions"][-1]["action"], "finish")
        self.assertTrue(result["audit_report"])
        self.assertTrue(result["verification_result"])
        self.assertEqual(self.choose.call_count, 3)
        for call in self.choose.call_args_list:
            self.assertIsInstance(call.args[1], int)
            for secret in ("private details", "0.9", "Flagged", "false-positive", QUOTE, DOC["url"]):
                self.assertNotIn(secret, str(call))

    def test_rejected_input_stops_locally(self):
        result = self.invoke(prep=lambda s: {"is_valid_image": False, "error": "Rejected"})
        self.assertEqual(result["attempts"], {"preprocessing": 1})
        self.choose.assert_not_called()

    def test_retry_classifier_once_and_never_retry_valid_prediction(self):
        for failures in (1, 2):
            worker = Mock(side_effect=[TimeoutError("private details")] * failures + [classified({})])
            result = self.invoke(classifier=worker)
            self.assertEqual(worker.call_count, 2)
            self.assertEqual(bool(result.get("final_report")), failures == 1)
            self.assertNotIn("private details", str(self.choose.call_args_list))

    def test_groq_can_decline_retry(self):
        self.choose.side_effect = lambda *args: "stop"
        result = self.invoke(classifier=Mock(side_effect=ConnectionError))
        self.assertEqual(result["attempts"]["classifier"], 1)
        self.assertNotIn("final_report", result)

    def test_missing_evidence_is_bounded(self):
        result = self.invoke(retrieval=lambda s: {"retrieved_evidence": []})
        self.assertEqual(result["attempts"]["retrieval"], 2)
        self.assertNotIn("reasoning", result["attempts"])
        self.assertFalse(result["verification_result"])
        self.assertIn("No verified explanation", result["final_report"])

    def test_rejected_summary_retries_with_exact_quote(self):
        def reasoning(state):
            if state["action"] == "quote":
                return hub.reasoning_agent(state)
            return {"explanation": {"citation": 1, "quote": "invented", "summary": "unsafe"}}
        result = self.invoke(reasoning=reasoning)
        self.assertEqual(result["attempts"]["reasoning"], 2)
        self.assertEqual(result["attempts"]["verifier"], 2)
        self.assertIn(QUOTE, result["final_report"])
        self.assertNotIn("unsafe", result["final_report"])

    def test_invalid_action_and_outage_cannot_skip_safety_steps(self):
        for choice in ("report", TimeoutError()):
            self.choose.side_effect = lambda stage, n, allowed: choice if isinstance(choice, str) else "invalid"
            if isinstance(choice, Exception):
                self.choose.side_effect = choice
            result = self.invoke()
            self.assertEqual(list(result["attempts"]), WORKERS)
            self.assertEqual(result["decisions"][2]["mode"], "local fallback")
            self.assertTrue(result["verification_result"])

    def test_report_retry_preserves_warning_and_reruns_only_report(self):
        def incomplete(state):
            if "report" not in state["attempts"]:
                return {"final_report": "partial"}
            return workflow.report(state)
        def export(state):
            return dict(prepared(state), is_export=True)
        result = self.invoke(report=incomplete, prep=export)
        self.assertEqual(result["attempts"]["report"], 2)
        self.assertEqual(result["attempts"]["classifier"], 1)
        self.assertIn(workflow.EXPORT_WARNING, result["final_report"])

    def test_verifier_outage_blocks_release(self):
        result = self.invoke(verify=Mock(side_effect=TimeoutError))
        self.assertFalse(result.get("prediction"))
        self.assertFalse(result.get("final_report"))
        self.assertNotIn("report", result["attempts"])

    def test_corrupt_heatmap_stops_audited_run(self):
        def bad(state):
            result = classified(state)
            result["views"]["Grad-CAM"] = b"invalid"
            return result
        result = self.invoke(classifier=bad)
        self.assertFalse(result.get("prediction"))
        self.assertNotIn("report", result["attempts"])
