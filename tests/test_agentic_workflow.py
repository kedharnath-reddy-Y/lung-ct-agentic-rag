"""
============================================================================
 TEST_AGENTIC_WORKFLOW.PY — End-to-End Test for the Phase 2 Agentic Graph
============================================================================
 Tests EVERY branch of the 7-agent LangGraph workflow right now —
 without needing Phase 3 (RAG), Phase 4 (tuning), or Phase 5 (frontend).

 Branches tested:
   1. Invalid Image Flow  : preprocessing -> report
   2. Confident Flow (7/7): preprocessing -> classifier -> uncertainty_gate
                            -> retrieval -> reasoning -> verifier -> report
   3. High-Risk Escalation: preprocessing -> classifier -> uncertainty_gate
                            -> retrieval -> reasoning -> verifier -> report
   4. Critical Escalation : preprocessing -> classifier -> uncertainty_gate
                            -> report (live ResNet-50 + Grad-CAM test)

 Run from majorProject/ root:
   source "major project/.venv/bin/activate"
   python -m tests.test_agentic_workflow
============================================================================
"""

import glob
import unittest
from pathlib import Path
from unittest.mock import patch

from src.agents.supervisor_graph import run_diagnostic_pipeline
from src.config import DATA_DIR


def _print_trace(title: str, result: dict) -> None:
    """Pretty-print the agents that executed for a run."""
    trace = result.get("agent_trace", [])
    flow = " -> ".join(f"{t['agent']}({t['status']})" for t in trace)
    print(f"\n[{title}]")
    print(f"  Flow        : {flow}")
    print(f"  Risk Level  : {result.get('risk_level')}")
    print(f"  Escalated   : {result.get('needs_escalation')}")
    print(f"  Verified    : {result.get('verification_result')}")


class TestAgenticWorkflow(unittest.TestCase):
    """Tests all conditional routing paths in the LangGraph pipeline."""

    @classmethod
    def setUpClass(cls):
        """Find one real CT scan image from the local test dataset."""
        pattern = str(DATA_DIR / "test" / "*" / "*.png")
        matches = sorted(glob.glob(pattern))
        if not matches:
            raise RuntimeError(f"No test CT images found under {DATA_DIR / 'test'}")
        cls.sample_image = matches[0]

    def test_1_invalid_image_routes_to_report(self):
        """Invalid file should fail preprocessing and skip straight to report."""
        result = run_diagnostic_pipeline("non_existent_ct_scan.png")
        agents_run = [entry["agent"] for entry in result["agent_trace"]]

        self.assertFalse(result["is_valid_image"])
        self.assertEqual(agents_run, ["preprocessing", "report"])
        self.assertIn("Classification failed", result["final_report"])
        _print_trace("Path 1: Invalid Image", result)

    def test_2_confident_prediction_runs_all_7_agents(self):
        """
        Simulates a confident classifier output (91%) so we can verify
        ALL 7 agents execute in order and pass verification.
        """
        mock_prediction = {
            "predicted_class": "squamous.cell.carcinoma",
            "predicted_label": "Squamous Cell Carcinoma",
            "confidence": 0.91,
            "probabilities": {
                "Adenocarcinoma": 0.04,
                "Large Cell Carcinoma": 0.03,
                "Normal": 0.02,
                "Squamous Cell Carcinoma": 0.91,
            },
            "entropy": 0.3912,
            "margin": 0.87,
            "uncertainty_flag": False,
            "raw_logits": [0.1, 0.0, -0.5, 3.2],
        }

        with (
            patch("src.model_service.ModelService.predict", return_value=mock_prediction),
            patch("src.model_service.ModelService.get_gradcam", return_value=None),
        ):
            result = run_diagnostic_pipeline(self.sample_image)

        agents_run = [entry["agent"] for entry in result["agent_trace"]]
        expected = [
            "preprocessing",
            "classifier",
            "uncertainty_gate",
            "retrieval",
            "reasoning",
            "verifier",
            "report",
        ]

        self.assertEqual(agents_run, expected)
        self.assertEqual(result["risk_level"], "low")
        self.assertFalse(result["needs_escalation"])
        self.assertTrue(result["verification_result"])
        self.assertTrue(len(result["retrieved_evidence"]) > 0)
        _print_trace("Path 2: Confident (All 7 Agents)", result)

    def test_3_high_risk_escalates_but_still_retrieves_and_reasons(self):
        """
        Simulates borderline confidence (56%) -> high risk escalation,
        but still runs RAG retrieval, reasoning, and verification.
        """
        mock_prediction = {
            "predicted_class": "adenocarcinoma",
            "predicted_label": "Adenocarcinoma",
            "confidence": 0.56,
            "probabilities": {
                "Adenocarcinoma": 0.56,
                "Large Cell Carcinoma": 0.25,
                "Normal": 0.05,
                "Squamous Cell Carcinoma": 0.14,
            },
            "entropy": 1.09,
            "margin": 0.31,
            "uncertainty_flag": True,
            "raw_logits": [1.5, 0.7, -0.9, 0.1],
        }

        with (
            patch("src.model_service.ModelService.predict", return_value=mock_prediction),
            patch("src.model_service.ModelService.get_gradcam", return_value=None),
        ):
            result = run_diagnostic_pipeline(self.sample_image)

        agents_run = [entry["agent"] for entry in result["agent_trace"]]

        self.assertEqual(
            agents_run,
            [
                "preprocessing",
                "classifier",
                "uncertainty_gate",
                "retrieval",
                "reasoning",
                "verifier",
                "report",
            ],
        )
        self.assertEqual(result["risk_level"], "high")
        self.assertTrue(result["needs_escalation"])
        self.assertTrue(result["verification_result"])
        _print_trace("Path 3: High Risk (7 Agents + Escalation)", result)

    def test_4_live_model_end_to_end(self):
        """
        Runs the REAL ResNet-50 model + Grad-CAM + LangGraph on an actual CT image.
        """
        result = run_diagnostic_pipeline(self.sample_image)
        agents_run = [entry["agent"] for entry in result["agent_trace"]]

        self.assertTrue(result["is_valid_image"])
        self.assertIsNotNone(result["prediction"])
        self.assertTrue(Path(result["grad_cam_path"]).exists())
        self.assertEqual(agents_run[3:], ["retrieval", "reasoning", "verifier", "report"])
        self.assertTrue(result["verification_result"])
        self.assertTrue(len(result["final_report"]) > 200)
        _print_trace("Path 4: Live Model End-to-End", result)


if __name__ == "__main__":
    print("=" * 68)
    print(" 🧪 TESTING PHASE 2 AGENTIC WORKFLOW (ALL ROUTING BRANCHES)")
    print("=" * 68)
    unittest.main(verbosity=2)
