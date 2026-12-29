"""Select relevant passages locally and verify each one against its reviewed record."""
from functools import lru_cache
from copy import deepcopy

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import CLASSES
from src.rag.build import BACKGROUND, CORPUS, DETAILS, EVIDENCE, GUIDELINES, MANIFEST, documents


def version():
    return tuple(path.stat().st_mtime_ns if path.exists() else 0
                 for path in (BACKGROUND, CORPUS, DETAILS, EVIDENCE, GUIDELINES, MANIFEST))


@lru_cache(maxsize=1)
def index(version):
    docs = documents()
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    texts = [" ".join((d["text"], d["source"], d["id"].replace(".", " "), d.get("plain", "")))
             for d in docs]
    matrix = vectorizer.fit_transform(texts)
    return docs, vectorizer, matrix


def topic(state):
    if state.get("route") == "screening_context":
        return "screening"
    return state["prediction"]["predicted_class"]


def primary_id(label):
    return "miss" if label in ("normal", "screening") else label


def retrieve(label, retry=False):
    if label not in (*CLASSES, "screening"):
        return []
    if label == "screening":
        query, context = "false-negative false-positive screening", ["alarm"]
    elif label == "normal":
        query, context = "false-negative normal screening CT scan pictures", ["ct-series"]
    else:
        query = label.replace(".", " ") + " biopsy tissue microscope cancer cells"
        context = [{"adenocarcinoma": "markers", "large.cell.carcinoma": "sample",
                    "squamous.cell.carcinoma": "biopsy"}[label]]

    if retry:
        # Direct lookup works even if the ranking service fails.
        docs = documents()
        ranked = docs
    else:
        docs, vectorizer, matrix = index(version())
        scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
        ranked = [docs[i] for i in scores.argsort()[::-1] if scores[i] > 0]

    primary = next((d for d in ranked if d["id"] == primary_id(label)), None)
    if not primary:
        return []
    specific = next((d for d in docs if d["id"] == "detail-" + label), None)
    detail = next((d for d in ranked if d["id"] in context), None)
    # A high similarity score alone cannot make a clinical recommendation applicable.
    guide = next((d for d in docs if label in d.get("applies_to", [])), None)
    return deepcopy([d for d in (primary, specific, detail, guide) if d])


def supports(state, doc, quote, summary):
    label = topic(state)
    if label not in (*CLASSES, "screening") or doc.get("id") != primary_id(label):
        return False
    if doc not in documents():
        return False
    expected = doc["text"].split(". ")[0].rstrip(".") + "."
    return quote == expected and (not summary or summary == doc["plain"])


def context_facts(state, evidence):
    label = topic(state)
    if label == "screening":
        titles = {"alarm": "False alarms"}
    elif label == "normal":
        titles = {"ct-series": "One image is only part of a scan"}
    else:
        titles = {"biopsy": "How tissue is checked", "sample": "How tissue is checked",
                  "markers": "How doctors tell cancer types apart"}
    reviewed = documents()
    seen = set()
    for number, doc in enumerate(evidence[1:], 2):
        if doc not in reviewed:
            continue
        if doc["id"] == "detail-" + label:
            title = doc["title"]
        elif doc["kind"] == "guideline" and label in doc["applies_to"]:
            title = doc["source"]
        else:
            title = titles.get(doc["id"])
        if title and title not in seen:
            seen.add(title)
            yield dict(title=title, text=doc["plain"], quote=doc["text"], citation=number)
