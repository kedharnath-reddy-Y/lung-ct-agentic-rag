"""Run from the project root with python -m unittest discover -s src/tests -p test_v5.py."""
from io import BytesIO
from PIL import Image
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import torch
from src.agents.slice_workflow import slice_pipeline
from src.locator_v5 import ASSETS, mask_point, predict
from src.report_pdf import make_slice_pdf


@patch.dict(os.environ, {"GROQ_API_KEY": "", "OPENAI_API_KEY": ""})
class V5Review(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_colab_scores(self):
        with np.load(ASSETS / "examples.npz", allow_pickle=False) as archive:
            results = predict(archive["images"])
            reference = archive["reference"][0]
        expected = [.9519487, .043269575, .95003104, .06476188, .01173304, .57704306]
        np.testing.assert_allclose(results["score"], expected, atol=.0001)
        self.assertTrue(reference[mask_point(results["mask"][0])])
        self.assertIsNone(mask_point(results["mask"][1]))
        self.assertEqual(results["shifted"].shape, (6,320,320))

    def test_export_workflow(self):
        with np.load(ASSETS / "examples.npz") as data:
            image = Image.fromarray(data["images"][0])
        for fmt in ("PNG", "JPEG"):
            with self.subTest(fmt=fmt):
                stream = BytesIO()
                image.convert("RGB").save(stream, format=fmt, quality=95)
                result = slice_pipeline.invoke({"export_bytes": stream.getvalue(), "agent_trace": []})
                self.assertEqual(result["export_bytes"], b"")
                self.assertTrue(result["needs_escalation"])
                self.assertIn("Experimental PNG/JPG", result["final_report"])
                self.assertTrue(result["verification_result"])
                self.assertTrue(make_slice_pdf(result).startswith(b"%PDF"))
                self.assertIsNotNone(result["prediction"]["marker"])
                self.assertIsNotNone(result["prediction"]["peak"])
                for view in ("Grad-CAM", "Mask", "Combined"):
                    self.assertNotEqual(result["views"][view], result["views"]["Original"])
                if fmt == "PNG":
                    self.assertAlmostEqual(result["prediction"]["score"], .9519487, places=4)

    def test_missing_support_model_keeps_only_verified_quote(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from src.agents.agent_5_reasoning import reasoning_agent
        from src.agents.agent_6_verifier import verifier_agent

        quote = "A sufficiently long quoted sentence from the retrieved passage."
        answer = {"summary": "Unverified claim", "quote": quote, "citation": 1}
        state = {"retrieved_evidence": [{"text": quote}]}
        with TemporaryDirectory() as folder, patch("src.agents.agent_5_reasoning.CACHE", Path(folder)):
            with patch("src.agents.agent_5_reasoning.cached_answer", return_value=answer):
                state.update(reasoning_agent(state))
        self.assertEqual(state["explanation"]["summary"], "")
        self.assertTrue(verifier_agent(state)["verification_result"])
        state["explanation"]["quote"] = "An invented quote that must be rejected."
        self.assertFalse(verifier_agent(state)["verification_result"])

    def test_bad_exports_stop(self):
        stream = BytesIO()
        Image.new("L", (320, 320)).save(stream, format="PNG")
        for raw in (b"", b"invalid", stream.getvalue()):
            result = slice_pipeline.invoke({"export_bytes": raw, "agent_trace": []})
            self.assertFalse(result["is_valid_image"])
            self.assertNotIn("prediction", result)

    def test_invalid_input_stops_before_classification(self):
        result = slice_pipeline.invoke({"dicom": b"invalid", "agent_trace": []})
        self.assertFalse(result["is_valid_image"])
        self.assertNotIn("prediction",result)
        self.assertEqual(result["dicom"], b"")

    def test_verified_review_and_disagreement(self):
        result = slice_pipeline.invoke({"example": 3, "agent_trace": []})
        self.assertTrue(result["needs_escalation"])
        self.assertTrue(result["verification_result"])
        self.assertIn("https://www.cancer.gov/", result["final_report"])
        self.assertIn("disagree", result["final_report"])
        self.assertTrue(make_slice_pdf(result).startswith(b"%PDF"))
        self.assertEqual(set(result["views"]), {"Original", "Combined", "Grad-CAM", "Mask"})
        self.assertEqual(result["agent_trace"][-1]["agent"],"report")
