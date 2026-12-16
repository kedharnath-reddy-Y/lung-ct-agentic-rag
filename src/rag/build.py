"""Refresh the local NCI reference passages with python -m src.rag.build."""
import json
from pathlib import Path

import requests
from bs4 import BeautifulSoup

CORPUS = Path(__file__).resolve().parents[2] / "knowledge_base" / "nci.json"
PAGES = {
    "https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq":
        ["_14_toc", "_48565_toc", "_47_toc", "_361_toc", "_48569_toc", "_454_toc", "_459_toc", "_468_toc"],
    "https://www.cancer.gov/types/lung/patient/lung-screening-pdq":
        ["_40", "_48", "_45", "_54"],
}


def passages(html, url, sections):
    page = BeautifulSoup(html, "html.parser")
    for anchor in sections:
        heading = page.find(id=anchor)
        if not heading:
            raise ValueError(f"Missing NCI section {url}#{anchor}")
        title = " ".join(heading.get_text().split())
        for paragraph in heading.find_next_siblings("p"):
            text = " ".join(paragraph.get_text().split())
            if text.endswith(":") and paragraph.find_next_sibling():
                items = paragraph.find_next_sibling().select("li")
                text += " " + " ".join(item.get_text(strip=True) for item in items)
            if len(text) >= 60 and text.endswith("."):
                yield {"source": f"NCI PDQ — {title}", "url": f"{url}#{anchor}", "text": text}


def build():
    documents = []
    for url, sections in PAGES.items():
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        documents.extend(passages(response.content, url, sections))
    if not documents:
        raise ValueError("No passages extracted")
    temporary = CORPUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(CORPUS)


if __name__ == "__main__":
    build()
