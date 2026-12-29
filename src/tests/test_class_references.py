"""Offline evidence checks for every class, including retry and altered sources."""
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

from src.agents.agent_5_reasoning import reasoning_agent
from src.agents.agent_6_verifier import verifier_agent
from src.config import CLASSES
from src.rag import build, class_reference


def verify(label, docs, action="summarize"):
    state = dict(classification=True, action=action, retrieved_evidence=docs,
                 prediction={"predicted_class": label})
    state.update(reasoning_agent(state))
    return verifier_agent(state)


class ClassReferences(TestCase):
    def test_curated_sources(self):
        docs = build.documents()
        self.assertEqual(len(docs), 54)
        self.assertEqual(len({d["text"] for d in docs}), len(docs))
        self.assertEqual({d["original_id"] for d in docs if d["kind"] == "education"},
                         {1, 5, 6, 7, 33, 34, 45, 49, 50, 51, 52, 60, 61, 62, 71})
        for doc in docs:
            self.assertTrue(doc["reviewed"] and doc["source_date"])
            self.assertTrue(doc["url"].startswith(("https://www.cancer.gov/", "https://www.nice.org.uk/", "https://www.cancer.org/", "https://pubmed.ncbi.nlm.nih.gov/", "https://www.uspreventiveservicestaskforce.org/", "https://www.cdc.gov/")))

    def test_ranked_and_direct_lookup(self):
        for label in CLASSES:
            for retry in (False, True):
                docs = class_reference.retrieve(label, retry)
                self.assertEqual(len(docs), 3 if label == "normal" else 4)
                self.assertEqual(docs[-1]["id"], "review" if label == "normal" else "sampling")
                for action in ("quote", "summarize"):
                    result = verify(label, docs, action)
                    self.assertTrue(result["verification_result"])
                    self.assertEqual([f["citation"] for f in result["reference_facts"]], list(range(1, len(docs)+1)))
                    self.assertIn(docs[-1]["plain"], result["clinical_reasoning"])
                    for fact in result["reference_facts"]:
                        self.assertIn(fact["quote"], docs[fact["citation"]-1]["text"])

    def test_invalid_guidance_is_never_shown(self):
        original = class_reference.retrieve("normal")
        wrong = class_reference.retrieve("adenocarcinoma")[-1]
        for change in (wrong, {"url": "https://example.org/"}, {"plain": "Skip all tests."},
                       {"text": "Modified recommendation"}, {"applies_to": ["adenocarcinoma"]}):
            docs = deepcopy(original)
            docs[-1].update(change)
            checked = verify("normal", docs)
            self.assertNotIn("NICE", checked["clinical_reasoning"])
            self.assertIn("No matching guideline", checked["verification_notes"])
        self.assertIn("NICE NG12", verify("normal", class_reference.retrieve("normal"))["clinical_reasoning"])

    def test_tampered_primary_or_missing_guideline(self):
        docs = class_reference.retrieve("normal")
        docs[0]["text"] += " Unsupported extra claim."
        self.assertFalse(verify("normal", docs)["verification_result"])
        with patch.object(build, "GUIDELINES", build.BASE / "absent-file.json"):
            result = verify("normal", class_reference.retrieve("normal", retry=True))
            self.assertTrue(result["verification_result"])
            self.assertIn("No matching guideline", result["verification_notes"])

    def test_inconclusive_is_screening_only(self):
        for retry in (False, True):
            self.assertEqual([d["id"] for d in class_reference.retrieve("screening", retry)],
                             ["miss", "alarm"])
        self.assertEqual(class_reference.retrieve("unknown"), [])
