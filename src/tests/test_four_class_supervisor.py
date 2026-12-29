"""Exercise the actual LangGraph routes with small in-memory worker results."""
import os
import unittest
from unittest.mock import patch

import numpy as np

from src.agents import classification as flow
from src.agents.agent_2_classifier import png
from src.agents import global_supervisor as supervisor
from src.config import CLASS_DISPLAY_NAMES


@patch.dict(os.environ, {"GROQ_API_KEY": "mock", "RAG_MODEL": "mock"})
class FourClassSupervisorTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("src.agents.agent_5_reasoning.explain", return_value=[]))
        self.choose = self.enterContext(patch("src.agents.supervisor.choose_action"))
        self.choose.return_value = "summarize"
        self.image = np.zeros((64, 64, 3), dtype=np.uint8)
        image_bytes = png(self.image)
        self.views = {"Original": image_bytes}
        self.prediction = dict(model="ResNet50", predicted_class="normal", predicted_label="Normal",
                               probabilities=dict.fromkeys(CLASS_DISPLAY_NAMES.values(), 0.0),
                               confidence=1.0, margin=1.0, entropy=0.0, has_heat=False)
        self.prediction["probabilities"]["Normal"] = 1.0

    def invoke(self, report=flow.classification_report):
        def prepare(state):
            return dict(classification=True, image=self.image, upload=b"", is_valid_image=True)

        def classify(state):
            return dict(prediction=self.prediction, views=self.views)

        graph = supervisor.build_supervised_graph(flow.State, flow.Upload, prepare, classify,
                                                  flow.check, report)
        return graph.invoke(dict(upload=b"input", dicom_input=False,
                                 last_worker="verifier", verification_result=True, image_path="legacy"))

    def test_only_reference_choice_goes_to_langchain(self):
        result = self.invoke()
        self.assertEqual([d["after"] for d in result["decisions"]],
                         ["start", "preprocessing", "classifier", "uncertainty_gate",
                          "retrieval", "reasoning", "verifier", "report"])
        self.assertNotIn("image_path", result)
        self.choose.assert_called_once()
        self.assertEqual(self.choose.call_args.args[2], ["summarize", "quote"])
        self.assertTrue(result["verification_result"])

    def test_invalid_score_or_overlay_stops_locally(self):
        self.prediction["margin"] = "bad"
        self.assertEqual(self.invoke()["decisions"][-1]["event"], "incomplete classification")
        self.prediction["margin"] = 1.0
        self.views["Original"] = b"broken"
        self.assertEqual(self.invoke()["decisions"][-1]["event"], "invalid overlay")
        self.choose.assert_not_called()

    def test_missing_scores_or_citations_block_release(self):
        for missing in ("Normal 100.00%", "https://"):
            def incomplete(state):
                output = flow.classification_report(state)
                output["final_report"] = output["final_report"].replace(missing, "")
                return output

            result = self.invoke(incomplete)
            self.assertEqual(result["attempts"]["report"], 2)
            self.assertEqual(result["decisions"][-1]["action"], "stop")
            self.assertFalse(result["final_report"])

    def test_bad_citation_falls_back_to_quote(self):
        def malformed(state):
            if state["action"] == "quote":
                return flow_reasoning(state)
            return {"explanation": {"citation": "1", "quote": "invalid"}}

        flow_reasoning = supervisor.reasoning_agent
        self.choose.side_effect = ["summarize", "quote"]
        with patch.object(supervisor, "reasoning_agent", malformed):
            result = self.invoke()
        self.assertEqual(result["attempts"]["reasoning"], 2)
        self.assertTrue(result["verification_result"])
        self.assertNotIn("invalid", result["final_report"])

    def test_provider_timeout_or_invalid_choice_uses_local_rules(self):
        for response in (TimeoutError(), "finish"):
            self.choose.side_effect = [response]
            result = self.invoke()
            self.assertEqual(result["decisions"][4]["mode"], "local fallback")
            self.assertEqual(result["decisions"][-1]["action"], "finish")

    def test_rate_limit_explains_fallback_without_exposing_details(self):
        error = RuntimeError("private provider message")
        error.status_code = 429
        self.choose.side_effect = error
        result = self.invoke()
        self.assertEqual(result["decisions"][4]["issue"], "Groq rate limit")
        self.assertNotIn("private provider message", str(result["decisions"]))
        self.assertTrue(result["verification_result"])
        self.assertEqual(result["decisions"][-1]["action"], "finish")

    def test_uncertain_and_abstain_routes(self):
        for top, route in [(.56, "screening_context"), (.42, "abstain")]:
            self.prediction.update(confidence=top, entropy=1.2, margin=top-.35)
            self.prediction["probabilities"].update(
                {"Normal": top, "Adenocarcinoma": .35, "Large Cell Carcinoma": .65-top})
            result = self.invoke()
            self.assertEqual(result["route"], route)
            self.assertTrue(result["needs_escalation"])
            self.assertIn(result["escalation_reason"], result["final_report"])
            if route == "abstain":
                self.assertNotIn("retrieval", result["attempts"])
                self.assertIn("No class selected", result["final_report"])
                self.assertFalse(result["reference_facts"])
            else:
                self.assertTrue(result["verification_result"])
                self.assertIn("screening", result["final_report"].lower())

    def test_verifier_failure_withholds_evidence_only(self):
        with patch.object(supervisor, "verifier_agent", side_effect=TimeoutError("sensitive")):
            result = self.invoke()
        self.assertEqual(result["attempts"]["verifier"], 2)
        self.assertFalse(result["verification_result"])
        self.assertIn("Normal 100.00%", result["final_report"])
        self.assertNotIn("https://", result["final_report"])
        self.assertNotIn("sensitive", str(result["agent_trace"]))

    def test_malformed_retrieval_does_not_overwrite_scores(self):
        with patch.object(supervisor, "retrieval_agent", return_value={"prediction": {}}):
            result = self.invoke()
        self.assertEqual(result["prediction"], self.prediction)
        self.assertFalse(result["reference_facts"])

    def test_corrupt_summary_is_replaced_by_exact_quote(self):
        from src.agents.agent_5_reasoning import cached_answer

        def corrupt(doc):
            return dict(cached_answer(doc), summary="This scan guarantees perfect health.")

        self.choose.side_effect = ["summarize", "quote"]
        with patch("src.agents.agent_5_reasoning.cached_answer", corrupt):
            result = self.invoke()
        self.assertTrue(result["verification_result"])
        self.assertEqual(result["attempts"]["verifier"], 2)
        self.assertNotIn("guarantees", result["final_report"])

    def test_direct_lookup_recovers_from_index_failure(self):
        self.choose.side_effect = ["retrieve_again", "summarize"]
        with patch("src.rag.class_reference.index", side_effect=ValueError):
            result = self.invoke()
        self.assertEqual(result["attempts"]["retrieval"], 2)
        self.assertTrue(result["verification_result"])
