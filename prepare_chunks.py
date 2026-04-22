import json
import re
from pathlib import Path
from typing import List, Dict, Any

INPUT_FILE = Path("scraped_data.json")
OUTPUT_FILE = Path("chunks.jsonl")

CHUNK_SIZE_WORDS = 350
CHUNK_OVERLAP_WORDS = 60


def normalize_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE_WORDS, overlap: int = CHUNK_OVERLAP_WORDS) -> List[str]:
    words = text.split()
    if not words:
        return []

    step = max(1, chunk_size - overlap)
    chunks = []
    for start in range(0, len(words), step):
        chunk_words = words[start:start + chunk_size]
        if len(chunk_words) < 30:
            continue
        chunks.append(" ".join(chunk_words))
    return chunks


def build_page_text(item: Dict[str, Any]) -> str:
    parts = []
    title = normalize_text(item.get("title", ""))
    headings = item.get("headings", []) or []
    content = normalize_text(item.get("content", ""))

    if title:
        parts.append(f"Title: {title}")
    if headings:
        parts.append("Headings: " + " | ".join(normalize_text(h) for h in headings if normalize_text(h)))
    if content:
        parts.append("Content: " + content)

    return "\n".join(parts).strip()


def main():
    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))

    out = []
    for i, item in enumerate(data):
        url = item.get("url", "")
        page_text = build_page_text(item)
        if not page_text:
            continue

        chunks = chunk_text(page_text)
        for j, chunk in enumerate(chunks):
            out.append({
                "id": f"page_{i}_chunk_{j}",
                "text": chunk,
                "metadata": {
                    "source_type": "website",
                    "url": url,
                    "title": item.get("title", ""),
                    "chunk_index": j
                }
            })

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for row in out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(f"Wrote {len(out)} chunks to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()