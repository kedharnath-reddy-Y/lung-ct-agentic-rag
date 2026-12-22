"""Run from the project root with python -m unittest discover -s checks."""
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
