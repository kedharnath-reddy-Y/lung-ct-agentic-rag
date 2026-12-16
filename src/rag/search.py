import json
from functools import lru_cache

from sklearn.feature_extraction.text import TfidfVectorizer

from src.rag.build import CORPUS


@lru_cache(maxsize=1)
def build_index(version):
    documents = json.loads(CORPUS.read_text(encoding="utf-8"))
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    vectors = vectorizer.fit_transform(
        f"{doc['source']} {doc['text']}" for doc in documents
    )
    return documents, vectorizer, vectors


def search(query, limit=3):
    if not query.strip() or not CORPUS.exists():
        return []
    documents, vectorizer, vectors = build_index(CORPUS.stat().st_mtime_ns)
    # TF-IDF vectors are normalized, so the dot product is cosine similarity.
    scores = (vectors @ vectorizer.transform([query]).T).toarray().ravel()
    results = []
    for index in scores.argsort()[::-1][:limit]:
        if scores[index] < 0.10:
            break
        results.append({**documents[index], "score": round(float(scores[index]), 3)})
    return results
