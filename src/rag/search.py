import json
import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import faiss
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.rag.build import CORPUS
from src.rag.models import CACHE, MODELS, run


def embed(texts):
    tokens, mask = run("embed", texts)
    vectors = (tokens * mask[:, :, None]).sum(axis=1) / mask.sum(axis=1, keepdims=True)
    vectors = vectors.astype("float32")
    faiss.normalize_L2(vectors)
    return vectors


@lru_cache(maxsize=1)
def build_index(version):
    raw = CORPUS.read_bytes()
    documents = json.loads(raw)
    texts = [f"{doc['source']} {doc['text']}" for doc in documents]
    vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
    sparse = vectorizer.fit_transform(texts)
    if not (CACHE / "embed/model_quantized.onnx").exists():
        return documents, vectorizer, sparse, None

    digest = sha256(raw + MODELS["embed"][1].encode()).hexdigest()
    path = CACHE / (digest + ".faiss")
    if path.exists():
        try:
            index = faiss.read_index(str(path))
            if index.ntotal == len(documents) and index.d == 384:
                return documents, vectorizer, sparse, index
        except RuntimeError:
            pass  # Rebuild a damaged local cache from the reference passages.
    index = faiss.IndexFlatIP(384)
    for start in range(0, len(texts), 8):
        index.add(embed(texts[start:start + 8]))
    with NamedTemporaryFile(dir=CACHE, delete=False) as temp:
        temp.write(faiss.serialize_index(index).tobytes())
    Path(temp.name).replace(path)
    return documents, vectorizer, sparse, index


def search(query, limit=3, section="", broaden=False, patient_phrase=""):
    if not query.strip() or not CORPUS.exists() or limit < 1:
        return []
    documents, vectorizer, sparse, index = build_index(CORPUS.stat().st_mtime_ns)
    query = re.sub(r"low[- ]dose (?:ct|computed tomography)\b", "low dose CT LDCT lung screening", query, flags=re.I)
    if "screen" in query.lower() and re.search(r"\b(miss|missed|undetected)\b", query, re.I):
        query += " false-negative"
    lexical = (sparse @ vectorizer.transform([query]).T).toarray().ravel()
    if index is None:
        scores = lexical
        threshold = 0.10
    else:
        distances, ids = index.search(embed([query]), len(documents))
        semantic = np.empty_like(lexical)
        semantic[ids[0]] = distances[0]
        scores = 0.65 * semantic + 0.35 * lexical
        threshold = 0.25

    candidates = [i for i in scores.argsort()[::-1]
                  if section in documents[i]["source"].lower()
                  and (not patient_phrase or ("/patient/" in documents[i]["url"]
                       and patient_phrase in documents[i]["text"].lower()))]
    if not candidates or scores[candidates[0]] < threshold:
        return []
    if not section and not patient_phrase and (CACHE / "rank/model_quantized.onnx").exists():
        candidates = candidates[:32 if broaden else 12]
        pairs = [(query, documents[i]["source"] + " " + documents[i]["text"]) for i in candidates]
        logits, _ = run("rank", pairs)
        scores[candidates] = 1 / (1 + np.exp(-logits.ravel()))
        candidates.sort(key=lambda i: scores[i], reverse=True)
        threshold = 0.05
    return [{**documents[i], "score": round(float(scores[i]), 3)}
            for i in candidates[:limit] if scores[i] >= threshold]
