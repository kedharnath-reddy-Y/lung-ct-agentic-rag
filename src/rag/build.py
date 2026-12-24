"""Validate the curated library offline with python -m src.rag.build."""
from hashlib import sha256
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent / "knowledge_base"
CORPUS = BASE / "nci.json"
GUIDELINES = BASE / "guidelines.json"
MANIFEST = BASE / "reviewed.json"


def fingerprint(doc):
    return sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def documents():
    """Ignore changed records until their wording, links and scope are reviewed."""
    approved = json.loads(MANIFEST.read_text())
    records = json.loads(CORPUS.read_text())
    if GUIDELINES.exists():
        records += json.loads(GUIDELINES.read_text())
    return [doc for doc in records if isinstance(doc, dict)
            and fingerprint(doc) == approved.get(doc.get("id"))]


def build():
    records = documents()
    ids = [doc["id"] for doc in records]
    approved = json.loads(MANIFEST.read_text())
    if sorted(ids) != sorted(approved):
        raise ValueError("Missing, duplicated or modified passage. Review the source before publishing.")
    print(f"Checked {len(records)} reviewed passages. The search index builds on first use.")


if __name__ == "__main__":
    build()
