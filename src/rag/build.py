"""Refresh the local NCI reference passages with python -m src.rag.build."""
import json
import re
from pathlib import Path

import requests
from bs4 import BeautifulSoup

CORPUS = Path(__file__).resolve().parents[2] / "knowledge_base" / "nci.json"
GUIDELINE = "https://www.uspreventiveservicestaskforce.org/uspstf/recommendation/lung-cancer-screening"
PAGES = {
    "https://www.cancer.gov/types/lung/hp/non-small-cell-lung-treatment-pdq":
        ["_484192", "_14_toc", "_48565_toc", "_47_toc", "_361_toc", "_48569_toc", "_454_toc", "_459_toc", "_468_toc",
         "_48567_toc", "_471_toc", "_484301_toc"],
    "https://www.cancer.gov/types/lung/patient/lung-screening-pdq":
        ["_40", "_48", "_45", "_54", "_15", "_28", "_33", "_51", "_75"],
    "https://www.cancer.gov/types/lung/patient/non-small-cell-lung-treatment-pdq":
        ["_120", "_124", "_263", "_267", "_271", "_477", "_136", "_641", "_128"],
    GUIDELINE: ["Practice Considerations"],
}


def passages(html, url, sections):
    page = BeautifulSoup(html, "html.parser")
    for anchor in sections:
        heading = page.find(id=anchor)
        if not heading:
            raise ValueError(f"Missing NCI section {url}#{anchor}")
        if heading.name == "p":
            yield {"source": "NCI PDQ — Non-small cell lung cancer (NSCLC)",
                   "url": f"{url}#{anchor}", "text": " ".join(heading.get_text().split())}
            continue
        if url == GUIDELINE:
            for paragraph in heading.find_all("p", recursive=False):
                section = paragraph.find_previous(["h3", "h4"]).get_text(strip=True)
                for ref in paragraph.select("sup"):
                    ref.decompose()
                text = " ".join(paragraph.get_text().split())
                yield {"source": f"USPSTF (2021) — {section}",
                       "url": url + "#Practice%20Considerations", "text": text}
            continue
        title = " ".join(heading.get_text().split())
        if anchor == "_120":
            yield {"source": "NCI PDQ — Definition of lung cancer",
                   "url": f"{url}#{anchor}", "text": title}
        for paragraph in heading.find_next_siblings():
            if paragraph.name in {"h2", "h3", "h4", "section"}:
                break
            if paragraph.name != "p":
                continue
            text = " ".join(paragraph.get_text().split())
            if text.endswith(":") and paragraph.find_next_sibling():
                items = paragraph.find_next_sibling().select("li")
                if "/patient/non-small" in url and items:
                    for item in items:
                        body = " ".join(item.get_text().split())
                        if len(body) > 40:
                            yield {"source": f"NCI PDQ — {title}", "url": f"{url}#{anchor}",
                                   "text": text + " " + body}
                    continue
                text += " " + " ".join(item.get_text(strip=True) for item in items)
            if len(text) >= 60 and text.endswith(".") and not text.startswith("For more information"):
                yield {"source": f"NCI PDQ — {title}", "url": f"{url}#{anchor}", "text": text}


def clean_text(text):
    text = text.replace("Enlarge", " ")
    text = re.sub(r"(?<=\.)(?=[A-Z][a-z])", " ", text)
    return " ".join(text.split())


def chunks(documents):
    for doc in documents:
        chunk = ""
        for sentence in re.split(r"(?<=\.)\s+", doc["text"]):
            if chunk and len(chunk) + len(sentence) > 850:
                yield {**doc, "text": clean_text(chunk)}
                chunk = ""
            chunk = (chunk + " " + sentence).strip()
        if chunk:
            yield {**doc, "text": clean_text(chunk)}


def build():
    documents = []
    for url, sections in PAGES.items():
        response = requests.get(url, timeout=30)
        response.raise_for_status()
        documents.extend(chunks(passages(response.content, url, sections)))
    if len({doc["text"] for doc in documents}) != 100:
        raise ValueError("Expected 100 unique passages. Review changes to the source pages before replacing the index.")
    temporary = CORPUS.with_suffix(".tmp")
    temporary.write_text(json.dumps(documents, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(CORPUS)


if __name__ == "__main__":
    build()
