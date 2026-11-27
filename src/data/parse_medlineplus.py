"""Phase 2: parse MedlinePlus health topics XML into clean JSONL documents."""
import json
import re
import sys
from pathlib import Path

from bs4 import BeautifulSoup
from lxml import etree

RAW_DIR = Path("data/raw")
OUT_PATH = Path("data/processed/documents.jsonl")
MIN_WORDS = 20  # drop records with almost no content


def html_to_text(html: str) -> str:
    """Convert the HTML inside <full-summary> to plain text."""
    soup = BeautifulSoup(html, "html.parser")
    # Put list items on their own lines with a dash so structure survives.
    for li in soup.find_all("li"):
        li.insert_before("\n- ")
    # Paragraph breaks.
    for p in soup.find_all("p"):
        p.insert_after("\n\n")
    for br in soup.find_all("br"):
        br.replace_with("\n")
    text = soup.get_text()
    return normalize(text)


def normalize(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)        # collapse spaces
    text = re.sub(r" *\n *", "\n", text)       # trim around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)     # max one blank line
    return text.strip()


def find_xml() -> Path:
    files = sorted(RAW_DIR.glob("mplus_topics_*.xml"))
    if not files:
        sys.exit("No mplus_topics_*.xml found in data/raw. Unzip it first.")
    return files[-1]  # newest by name (the name contains the date)


def parse(xml_path: Path) -> list[dict]:
    # Safe parser: no DTD loading, no network access.
    parser = etree.XMLParser(load_dtd=False, no_network=True, resolve_entities=False)
    root = etree.parse(str(xml_path), parser).getroot()

    docs, seen_urls, seen_text = [], set(), set()
    stats = {"total": 0, "non_english": 0, "short": 0, "duplicate": 0}

    for topic in root.findall("health-topic"):
        stats["total"] += 1
        if topic.get("language") != "English":
            stats["non_english"] += 1
            continue

        title = (topic.get("title") or "").strip()
        url = (topic.get("url") or "").strip()
        summary_html = topic.findtext("full-summary") or ""
        text = html_to_text(summary_html)

        if len(text.split()) < MIN_WORDS:
            stats["short"] += 1
            continue

        key = text.lower()
        if url in seen_urls or key in seen_text:
            stats["duplicate"] += 1
            continue
        seen_urls.add(url)
        seen_text.add(key)

        docs.append({
            "id": topic.get("id"),
            "title": title,
            "url": url,
            "source": "MedlinePlus (U.S. National Library of Medicine)",
            "also_called": [e.text.strip() for e in topic.findall("also-called") if e.text],
            "groups": [g.text.strip() for g in topic.findall("group") if g.text],
            "date_created": topic.get("date-created"),
            "text": text,
        })

    print(f"Stats: {stats}")
    return docs


def save(docs: list[dict]) -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    print(f"Saved {len(docs)} documents to {OUT_PATH}")


if __name__ == "__main__":
    xml_path = find_xml()
    print(f"Parsing {xml_path}")
    save(parse(xml_path))