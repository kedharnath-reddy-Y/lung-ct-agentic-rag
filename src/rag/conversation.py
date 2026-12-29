"""Resolve short questions locally without sending the prediction or chat history."""
import re

from src.rag.explanations import explain
from src.rag.questions import ask


def respond(question, result=None, history=()):
    words = re.findall(r"[a-z]+", question.lower())
    vague = set(words) <= set(
        "please can could you tell me explain about what is does mean meaning means this that it "
        "more again simple simpler in terms words language detail details give an a the of "
        "describe elaborate on result prediction label class condition disease above understand "
        "help my scan image report why how and to for i want know".split())
    if not words:
        return {"message": "Please enter a question about lung cancer or CT screening.", "sources": {}}
    explicit_result = bool({"prediction", "result", "label", "scan", "report", "image"} & set(words))
    if vague and not explicit_result and history:
        previous = history[0][1]
        if previous.get("sources") and not previous.get("local"):
            return ask("Explain the main idea of these passages in simpler words. "
                       "Use a practical distinction that helps a beginner understand the topic.",
                       list(previous["sources"].values()))
    if vague:
        if not result or not result.get("prediction"):
            return {"message": "This app compares one chest CT slice with four training labels. "
                    "Please upload a slice to see its scores and an explanation. "
                    "You can also ask about a specific topic, such as how a biopsy works.", "sources": {}}
        if result.get("route") != "class_context" or not result.get("verification_result"):
            return {"message": result["interpretation"], "sources": {}}
        pred = result["prediction"]
        docs = result["retrieved_evidence"]
        guide = explain(pred["predicted_class"], docs, simple=True)
        if not guide:
            guide = (result.get("explanation") or {}).get("guide", [])
        intro = (f'The closest match was {pred["predicted_label"]}. The score compares four image '
                 'labels. It cannot establish a diagnosis or rule out cancer.')
        if not guide:
            intro += " " + " ".join(f["text"] for f in result["reference_facts"][:2])
        return {"local": True, "intro": intro, "paragraphs": guide, "sources": dict(enumerate(docs, 1))}
    if {"score", "confidence", "probability", "percentage", "scores"} & set(words) and result and result.get("prediction"):
        return {"message": result["interpretation"] + " The score is not a person's chance of having cancer.", "sources": {}}
    # Short follow-ups about symptoms and tests use general lung cancer context.
    # Never expand a question with the scan-derived label.
    if re.search(r"\b(it|this|its|that|these|they)\b", question, re.I) and not re.search(
        r"\b(cancer|carcinoma|adenocarcinoma|biopsy|screening)\b", question, re.I
    ):
        question = "General lung cancer education. " + question
    return ask(question)
