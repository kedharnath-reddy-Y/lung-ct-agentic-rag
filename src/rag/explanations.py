"""Generate public topic guides together. Select the matching one only locally."""
from functools import lru_cache
import os
import re

from src.config import CLASSES
from src.rag.class_reference import retrieve, version
from src.rag.questions import complete


@lru_cache(maxsize=2)
def public_explanations(library_version, model, simple=False):
    groups = {label: retrieve(label) for label in CLASSES}
    # Each topic gets a definition and supporting detail, then a testing paragraph.
    topics = {}
    for label, docs in groups.items():
        if not docs:
            continue
        topics[label] = []
        for group in (docs[:2], docs[2:]):
            passage = " ".join(d["text"] + " " + d.get("plain", "") for d in group)
            topics[label].append(passage)
    prompt = """Write connected, plain-English paragraphs for a lung cancer education app.
Return JSON with this exact shape, replacing each string with 2 or 3 short sentences.
{"adenocarcinoma":["meaning","testing"],"large.cell.carcinoma":["meaning","testing"],
"normal":["meaning","review"],"squamous.cell.carcinoma":["meaning","testing"]}
For each topic, use ONLY its first passage for meaning. Begin with the cancer name,
explain which cells it starts in, define any unfamiliar terms, then give the distinctive
detail in that passage. For normal, explain how screening can miss cancer and the limits
of one CT slice. Use ONLY the second passage for the second paragraph. Explain how
tissue is checked if a sample is taken, or why clinical results are reviewed for normal.
Do not add mechanisms, advice, treatment, prognosis or facts beyond the passage.
Avoid jargon, repetition, headings and quotation marks within paragraphs."""
    if simple:
        prompt += " Retell this in shorter sentences, using very simple words and no jargon."
    draft = complete(prompt, topics)
    candidates = {}
    for i, label in enumerate(topics):
        texts = draft.get(label)
        if not isinstance(texts, list) or len(texts) != 2:
            continue
        for j, text in enumerate(texts):
            if not isinstance(text, str) or not 30 <= len(text) <= 850:
                continue
            candidates[f"p{2*i+j}"] = {"draft": text, "passage": topics[label][j]}
    if not candidates:
        raise ValueError("No usable topic explanations")
    checked = complete("""Edit each draft for accuracy against ONLY its accompanying passage.
Delete unsupported claims and keep qualifiers. Keep the explanation clear for a beginner.
Do not introduce new facts. Never tell a person they have a disease. Do not add treatment
advice. Use null if nothing is supported. Return a JSON object with the same keys as the
input and the corrected paragraph as a plain string for each key, e.g. {"p0":"..."}.""", candidates)
    result = {}
    for i, label in enumerate(topics):
        for j in range(2):
            key = f"p{2*i+j}"
            text = checked.get(key)
            if key not in candidates or not isinstance(text, str) or not 30 <= len(text) <= 850:
                continue
            if re.search(r"https?://|\d|\b(you|your|always|guarantees?|treatments?|therapy)\b", re.sub(r"3.?D", "", text, flags=re.I), re.I):
                continue
            if not j and label != "normal" and label.replace(".", " ") not in text.lower():
                continue
            result[label, j] = text
    if not result:
        raise ValueError("No checked explanations")
    return result


def explain(label, docs, simple=False):
    if not os.getenv("GROQ_API_KEY") or label not in CLASSES or not docs:
        return []
    try:
        if docs != retrieve(label):
            return []
        batch = public_explanations(version(), os.getenv("RAG_MODEL"), simple)
        if (label, 0) not in batch:
            batch = public_explanations(version(), os.getenv("RAG_MODEL"), not simple)
        if (label, 0) not in batch:
            return []
        return [{"text": batch[label, i], "sources": list(range(start, end))}
                for i, (start, end) in enumerate(((1, 3), (3, len(docs)+1)))
                if (label, i) in batch and start < end]
    except Exception:
        return []
