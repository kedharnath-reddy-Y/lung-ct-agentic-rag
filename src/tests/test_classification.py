"""Checks for the four-class workflow, with no network or training requirement."""
import csv
from hashlib import sha256
from io import StringIO
import os
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from src.agents.classification import build_graph
from src.agents.agent_1_prep import decode
from src.agents.agent_2_classifier import service
from src.agents.agent_4_retrieval import retrieval_agent
from src.agents.agent_5_reasoning import reasoning_agent
from src.agents.agent_6_verifier import verifier_agent
from src.config import CLASSES, DATA_DIR, PROJECT_ROOT
from src.model_service import resize, torch
from src.report_pdf import make_pdf

EXAMPLES = DATA_DIR.parent / "Classification examples"
EXPORT = PROJECT_ROOT / "Experiments/Classification/ResNet50 Baseline/Results/CT_ResNet50_results.zip"


@patch.dict(os.environ, {"GROQ_API_KEY": "", "OPENAI_API_KEY": ""})
class ClassificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.graph = build_graph()

    def test_bad_input(self):
        result = self.graph.invoke({"upload": b"not an image", "dicom_input": False})
        self.assertFalse(result.get("prediction"))
        self.assertEqual(result["attempts"], {"preprocessing": 1})
        self.assertFalse(result["upload"])

    def test_checkpoint(self):
        scores, overlay = service().analyze(np.zeros((128, 128, 3), dtype=np.uint8))
        self.assertEqual(overlay is not None, scores["has_heat"])
        self.assertAlmostEqual(sum(scores["probabilities"].values()), 1, places=5)
        self.assertEqual(scores["confidence"], max(scores["probabilities"].values()))

    def test_evidence_is_specific_to_each_class(self):
        for label in CLASSES:
            state = dict(classification=True, prediction={"predicted_class": label})
            state.update(retrieval_agent(state))
            state.update(reasoning_agent(state))
            checked = verifier_agent(state)
            self.assertTrue(checked["verification_result"], label)
            self.assertEqual(len(checked["reference_facts"]), 3 if label == "normal" else 4)
            guide = state["retrieved_evidence"][-1]
            self.assertIn(label, guide["applies_to"])
            self.assertEqual(guide["id"], "review" if label == "normal" else "sampling")
            self.assertIn(guide["plain"], checked["clinical_reasoning"])
            state["retrieved_evidence"][1]["url"] = "https://example.org/"
            self.assertEqual(len(verifier_agent(state)["reference_facts"]), len(checked["reference_facts"]) - 1)
            quote = checked["reference_facts"][0]["quote"]
            self.assertIn(quote, state["retrieved_evidence"][0]["text"])
            state["prediction"]["predicted_class"] = "normal" if label != "normal" else CLASSES[0]
            self.assertFalse(verifier_agent(state)["verification_result"])

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_missing_evidence_preserves_scores(self):
        data = (EXAMPLES / "normal.png").read_bytes()
        with patch("src.rag.class_reference.retrieve", return_value=[]):
            result = self.graph.invoke({"upload": data, "dicom_input": False})
        self.assertEqual(result["attempts"]["retrieval"], 2)
        self.assertFalse(result["verification_result"])
        self.assertFalse(result["reference_facts"])
        self.assertEqual(result["prediction"]["predicted_class"], "normal")
        self.assertNotIn("cancer.gov", result["final_report"])

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_router_cannot_distinguish_labels_by_passage_count(self):
        calls = []
        for label in ("normal", "adenocarcinoma"):
            data = (EXAMPLES / (label + ".png")).read_bytes()
            with patch("src.agents.global_supervisor.select_action",
                       side_effect=lambda stage, count, actions: (actions[0], "local", "")) as router:
                self.graph.invoke({"upload": data, "dicom_input": False})
                calls.append(router.call_args_list)
        self.assertTrue(calls[0])
        self.assertEqual(*calls)

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_full_graph_and_reports(self):
        for label in CLASSES:
            data = (EXAMPLES / (label + ".png")).read_bytes()
            result = self.graph.invoke({"upload": data, "dicom_input": False})
            self.assertEqual(result["prediction"]["predicted_class"], label)
            self.assertEqual("Grad-CAM" in result["views"], label != "normal")
            self.assertEqual(result["decisions"][-1]["action"], "finish")
            self.assertEqual(list(result["attempts"]), ["preprocessing", "classifier", "uncertainty_gate",
                                                       "retrieval", "reasoning", "verifier", "report"])
            self.assertTrue(result["verification_result"])
            self.assertIn(result["retrieved_evidence"][0]["url"], result["final_report"])
            self.assertNotIn("Cutoff", result["final_report"])
            guide = result["retrieved_evidence"][-1]
            self.assertIn(guide["url"], result["final_report"])
            self.assertIn(guide["plain"], result["final_report"])
            if label == "normal":
                self.assertIn("cannot rule out", result["final_report"])
            self.assertTrue(make_pdf(result, result["views"]["Original"]).startswith(b"%PDF"))

    @unittest.skipUnless(EXPORT.exists() and (DATA_DIR / "test").exists(), "Local Kaggle evaluation files")
    def test_replay_colab(self):
        with ZipFile(EXPORT) as archive:
            rows = list(csv.DictReader(StringIO(archive.read("test_predictions.csv").decode())))
            audit = csv.DictReader(StringIO(archive.read("split_audit.csv").decode()))
            hashes = {row["file"]: row["digest"] for row in audit if row["kept"] == "True"}
        self.assertEqual(len(rows), 288)
        correct = 0
        for row in rows:
            path = DATA_DIR / row["file"].removeprefix("Data/")
            rgb = decode(path.read_bytes(), False)
            self.assertEqual(sha256(resize(rgb).tobytes()).hexdigest(), hashes[row["file"]])
            p, _ = service().analyze(rgb)
            self.assertEqual(p["predicted_class"], row["prediction"])
            for value, key in zip(p["probabilities"].values(), CLASSES):
                self.assertAlmostEqual(value, float(row[key]), delta=1e-4)
            correct += p["predicted_class"] == path.parent.name
        self.assertEqual(correct, 247)

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_streamlit_upload_replacement(self):
        from streamlit.testing.v1 import AppTest
        if not hasattr(AppTest, "file_uploader"):
            self.skipTest("Requires Streamlit file uploader testing support")
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        self.assertFalse(app.selectbox)
        for label in CLASSES:
            data = (EXAMPLES / (label + ".png")).read_bytes()
            app.file_uploader[0].set_value(("scan.png", data, "image/png")).run()
            self.assertFalse(app.exception or app.error)
            result = app.session_state["class_result"]
            self.assertEqual(result["prediction"]["predicted_class"], label)
            self.assertEqual([button.label for button in app.get("download_button")], ["Download PDF"])
            self.assertTrue(any("Agent workflow" in item.label for item in app.expander))
            guide = result["retrieved_evidence"][-1]
            self.assertTrue(any(guide["plain"] in item.value and guide["url"] in item.value
                                for item in app.markdown))
            self.assertTrue(any("LangGraph supervisor" in item.value for item in app.caption))
        app.file_uploader[0].set_value(("bad.png", b"bad", "image/png")).run()
        self.assertTrue(app.error)
        self.assertFalse(app.get("download_button"))
        app.file_uploader[0].set_value(None).run()
        self.assertNotIn("class_result", app.session_state)

    @unittest.skipUnless((PROJECT_ROOT / "Data/V5 DICOM/Case-01.dcm").exists(), "Optional local DICOM")
    def test_dicom_label_warning(self):
        data = (PROJECT_ROOT / "Data/V5 DICOM/Case-01.dcm").read_bytes()
        result = self.graph.invoke({"upload": data, "dicom_input": True})
        self.assertIn("Experimental DICOM", result["final_report"])
        self.assertFalse(result["upload"])

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_toolbar_blank_and_jpeg(self):
        from io import BytesIO
        from PIL import Image, ImageDraw
        image = Image.open(EXAMPLES / "normal.png").convert("L")
        screenshot = Image.new("L", (image.width, image.height + 48), 30)
        screenshot.paste(image, (0, 48))
        ImageDraw.Draw(screenshot).text((10, 10), "Viewer File Edit Tools", fill=255)
        for invalid in (screenshot, Image.new("L", image.size, 100)):
            stream = BytesIO()
            invalid.save(stream, "PNG")
            result = self.graph.invoke(dict(upload=stream.getvalue(), dicom_input=False))
            self.assertEqual(result["attempts"], {"preprocessing": 1})
        stream = BytesIO()
        image.save(stream, "JPEG")
        self.assertEqual(decode(stream.getvalue(), False).shape[:2], (image.height, image.width))

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_pdf_failure_keeps_result(self):
        from streamlit.testing.v1 import AppTest
        with patch("src.report_pdf.make_pdf", side_effect=RuntimeError("private")):
            app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
            data = (EXAMPLES / "normal.png").read_bytes()
            app.file_uploader[0].set_value(("scan.png", data, "image/png")).run()
            self.assertFalse(app.exception or app.error)
            self.assertTrue(app.session_state["class_result"]["final_report"])
            self.assertFalse(app.get("download_button"))
            self.assertIn("PDF unavailable", app.warning[0].value)

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_screenshot_signals_stop_before_classification(self):
        from io import BytesIO
        from PIL import Image, PngImagePlugin
        from streamlit.testing.v1 import AppTest
        data = (EXAMPLES / "normal.png").read_bytes()
        metadata = PngImagePlugin.PngInfo()
        metadata.add_text("Software", "Snipping Tool")
        stream = BytesIO()
        with Image.open(BytesIO(data)) as image:
            image.save(stream, "PNG", pnginfo=metadata)
        app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
        for name, content in [("Screen Shot 2026.png", data), ("scan.png", stream.getvalue())]:
            app.file_uploader[0].set_value((name, content, "image/png")).run()
            self.assertIn("screenshot", app.error[0].value)
            self.assertEqual(app.session_state["class_result"]["attempts"], {"preprocessing": 1})
            self.assertFalse(app.get("download_button"))

    def test_non_chest_dicom_is_rejected(self):
        from types import SimpleNamespace
        head = SimpleNamespace(Modality="CT", Rows=512, Columns=512, BodyPartExamined="HEAD")
        with patch("pydicom.dcmread", return_value=head):
            with self.assertRaisesRegex(ValueError, "chest CT"):
                decode(b"example", True)

    @unittest.skipUnless(EXAMPLES.is_dir(), "Optional local example files")
    def test_uncertain_streamlit_results(self):
        from streamlit.testing.v1 import AppTest
        from src.model_service import ModelService
        data = (EXAMPLES / "normal.png").read_bytes()
        rgb = decode(data, False)
        prediction, overlay = service().analyze(rgb)
        for score, route in [(.55, "screening_context"), (.40, "abstain")]:
            prediction.update(confidence=score, margin=score-.35, entropy=1.2)
            prediction["probabilities"].update({"Normal": score, "Adenocarcinoma": .35,
                                                "Large Cell Carcinoma": .65-score,
                                                "Squamous Cell Carcinoma": 0.0})
            with patch.object(ModelService, "analyze", return_value=(prediction, overlay)):
                app = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=60).run()
                app.file_uploader[0].set_value(("scan.png", data, "image/png")).run()
                self.assertFalse(app.exception or app.error)
                result = app.session_state["class_result"]
                self.assertEqual(result["route"], route)
                self.assertTrue(app.warning)
                self.assertTrue(result["pdf"].startswith(b"%PDF"))
