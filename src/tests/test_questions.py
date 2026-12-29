from unittest import TestCase
from unittest.mock import patch

from src.rag.questions import ask, search, NO_ANSWER, OFFLINE


class QuestionTests(TestCase):
    def test_retrieval_tracks_question(self):
        def ids(q):
            return {d["id"] for d in search(q)}
        self.assertTrue({"nlst", "nelson"} <= ids("What did screening trials show?"))
        self.assertTrue({"confirmation", "sampling"} <= ids("Why biopsy after CT?"))
        comparison = ids("Compare adenocarcinoma and squamous cell carcinoma")
        self.assertTrue({"adenocarcinoma", "squamous.cell.carcinoma"} <= comparison)
        self.assertNotIn("detail-large.cell.carcinoma", comparison)

    @patch("src.rag.questions.complete")
    def test_retrieval_before_generation_and_claim_filtering(self, complete):
        q = "What is staging?"
        complete.side_effect = [{"paragraphs": [
            {"text": "Staging describes the extent of the disease.", "sources": [1]},
            {"text": "This claim is unsupported.", "sources": [2]},
            {"text": "A biopsy is required for every diagnosis.", "sources": [1]},
            {"text": "The result is 99%.", "sources": [1]}]}, {"p0": True, "p1": False}]
        result = ask(q)
        payload = complete.call_args_list[0].args[1]
        self.assertEqual(set(payload), {"question", "evidence"})
        self.assertEqual(payload["evidence"][0]["passage"], search(q)[0]["text"])
        self.assertEqual(len(result["paragraphs"]), 1)
        self.assertEqual(list(result["sources"]), [1])

    @patch("src.rag.questions.complete")
    def test_failure_and_missing_sources(self, complete):
        self.assertEqual(ask("zzzzzz")["message"], NO_ANSWER)
        self.assertFalse(ask("Can you diagnose my scan?")["sources"])
        complete.assert_not_called()
        complete.return_value = {"paragraphs": [{"text": "Unsupported claim", "sources": [77]}]}
        self.assertEqual(ask("What is staging?")["message"], OFFLINE)
        complete.side_effect = RuntimeError("private")
        self.assertEqual(ask("What is staging?")["message"], OFFLINE)

    def test_screenshot_question_without_result_or_when_uncertain(self):
        from src.rag.conversation import respond
        self.assertIn("upload", respond("explain about this")["message"])
        result = dict(route="abstain", prediction={"predicted_label": "Normal"}, interpretation="No class selected.")
        self.assertEqual(respond("explain about this", result)["message"], "No class selected.")

    @patch("src.rag.conversation.ask")
    def test_follow_up_uses_previous_public_sources(self, ask_question):
        from src.rag.conversation import respond
        docs = search("bronchoscopy")
        respond("explain about this", None, [("earlier", {"sources": dict(enumerate(docs))})])
        self.assertEqual(ask_question.call_args.args[1], docs)
        self.assertNotIn("earlier", ask_question.call_args.args[0])

    def test_public_generation_and_local_selection(self):
        import os
        from src.config import CLASSES
        from src.rag.class_reference import retrieve
        from src.rag.explanations import public_explanations
        from src.rag.conversation import respond
        from src.agents.agent_5_reasoning import reasoning_agent
        from src.agents.agent_6_verifier import verifier_agent

        def public_reply(prompt, payload):
            if "p0" in payload:
                return {key: item["draft"] for key, item in payload.items()}
            self.assertEqual(list(payload), CLASSES)
            return {key: [key.replace(".", " ") + " is the subject of this public guide.",
                          "This explanation covers the related clinical tests."] for key in payload}

        public_explanations.cache_clear()
        self.addCleanup(public_explanations.cache_clear)
        with patch.dict(os.environ, {"GROQ_API_KEY": "mock"}), patch(
            "src.rag.explanations.complete", side_effect=public_reply
        ) as provider:
            for label in CLASSES:
                state = dict(route="class_context", classification=True, action="summarize",
                             prediction=dict(predicted_class=label, predicted_label=label,
                                             probabilities={"one": .9, "two": .1}),
                             retrieved_evidence=retrieve(label))
                state.update(reasoning_agent(state))
                state.update(verifier_agent(state))
                self.assertTrue(state["verification_result"])
                self.assertIn("public guide", state["clinical_reasoning"])
                result = respond("explain about this", state)
                self.assertIn(label.replace(".", " "), result["paragraphs"][0]["text"])
            self.assertEqual(provider.call_count, 4)
