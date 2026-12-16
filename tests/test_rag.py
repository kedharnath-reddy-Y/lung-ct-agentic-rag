import unittest
from unittest.mock import patch

from src.agents.agent_4_retrieval import retrieval_agent
from src.agents.agent_5_reasoning import reasoning_agent
from src.agents.agent_6_verifier import verifier_agent
from src.config import CLASSES
from src.rag.search import search


class RetrievalTests(unittest.TestCase):
    def test_all_labels(self):
        for label in CLASSES:
            with self.subTest(label=label):
                result = retrieval_agent({"prediction": {"predicted_class": label}})
                doc = result["retrieved_evidence"][0]
                expected = "false-negative" if label == "normal" else label.replace(".", " ")
                self.assertIn(expected, doc["text"].lower())
                self.assertTrue(doc["url"].startswith("https://www.cancer.gov/"))

    def test_no_match(self):
        self.assertEqual(search("volcanology"), [])
        self.assertFalse(verifier_agent(reasoning_agent({}))["verification_result"])

    @patch.dict("os.environ", {"RAG_MODEL": "mock", "OPENAI_API_KEY": "mock"})
    @patch("src.agents.agent_5_reasoning.generate")
    def test_bad_citation_and_api_failure(self, generate):
        state = {"topic": "Adenocarcinoma",
                 "retrieved_evidence": search("adenocarcinoma")}
        generate.return_value = {"citation": 99, "quote": "invented", "summary": "unsupported"}
        state.update(reasoning_agent(state))
        result = verifier_agent(state)
        self.assertFalse(result["verification_result"])
        self.assertNotIn("unsupported", result["clinical_reasoning"])
        generate.side_effect = TimeoutError
        state.update(reasoning_agent(state))
        self.assertTrue(verifier_agent(state)["verification_result"])
