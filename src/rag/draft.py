"""Draft public explanations for review. Never send uploads or predictions."""
import json
import os

from langchain_openai import ChatOpenAI

import src.config  # Load the local environment.
from src.rag.build import documents


def draft():
    records = {d["id"]: d["text"] for d in documents() if "plain" in d}
    model = ChatOpenAI(model=os.getenv("RAG_MODEL") or "openai/gpt-oss-20b",
                       api_key=os.environ["GROQ_API_KEY"], base_url="https://api.groq.com/openai/v1",
                       temperature=0, max_tokens=3500, reasoning_effort="low", timeout=45, max_retries=0)
    prompt = """Simplify each public lung education passage for a reader with no medical training.
Return one paragraph per key, starting each with its key. Give each passage two short
sentences, explaining technical terms in everyday English. For each cancer explain what
the name means, focusing on the cells, not a scan. For large cell distinguish cell size
from tumor size. Preserve uncertainty and scope. Use only the supplied passage for each
entry. No personal advice, diagnoses, headings or extra claims. Keep NICE attribution for
sampling and review. Do not repeat boilerplate. Passages follow.\n"""
    reply = model.invoke(prompt + json.dumps(records))
    if not reply.content:
        raise ValueError("Groq returned no draft")
    return reply.content


if __name__ == "__main__":
    print(draft())
