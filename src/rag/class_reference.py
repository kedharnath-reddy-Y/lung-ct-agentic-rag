"""Rank NCI patient passages locally and constrain the result to the top class."""
from functools import lru_cache
import json

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import CLASSES
from src.rag.build import CORPUS


@lru_cache(maxsize=1)
def index(version):
    docs = [d for d in json.loads(CORPUS.read_text()) if "/patient/" in d["url"]]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    matrix = vectorizer.fit_transform([doc["text"] for doc in docs])
    return docs, vectorizer, matrix


def matches(label, doc):
    if label not in CLASSES:
        return False
    term = "false-negative" if label == "normal" else label.replace(".", " ") + " is a type of lung cancer"
    page = "lung-screening-pdq" if label == "normal" else "non-small-cell-lung-treatment-pdq"
    return (doc["url"].split("#")[0] == "https://www.cancer.gov/types/lung/patient/" + page
            and term in doc["text"].lower())


def retrieve(label, retry=False):
    if label not in CLASSES:
        return []
    docs, vectorizer, matrix = index(CORPUS.stat().st_mtime_ns)
    term = "false-negative screening test results normal" if label == "normal" else label.replace(".", " ")
    query = term if retry else term + " lung cancer"
    scores = (matrix @ vectorizer.transform([query]).T).toarray().ravel()
    for i in scores.argsort()[::-1]:
        if scores[i] > 0 and matches(label, docs[i]):
            return [{**docs[i], "score": float(scores[i])}]
    return []
