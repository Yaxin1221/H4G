"""
view_chunks.py — Inspect chunks.pkl without re-running the whole pipeline.

chunks.pkl is just a pickled list[Document] (from langchain_core.documents),
each with .page_content (str) and .metadata (dict) — same Documents that get
embedded and indexed into Qdrant in process_scraped.py.

Usage:
    python view_chunks.py                      # summary + first 5 chunks
    python view_chunks.py --n 20                # show first 20 chunks
    python view_chunks.py --url malaysia         # filter: url contains "malaysia"
    python view_chunks.py --section coi          # filter: metadata.section == "coi"
    python view_chunks.py --country syria        # filter: metadata.country == "syria"
    python view_chunks.py --heading-stats         # just print heading-null/cross-link/etc stats
    python view_chunks.py --full                 # don't truncate page_content
"""

import argparse
import pickle
from collections import Counter

parser = argparse.ArgumentParser()
parser.add_argument("--file", default="chunks.pkl", help="Path to the pickle file")
parser.add_argument("--n", type=int, default=5, help="Number of chunks to print")
parser.add_argument("--url", default=None, help="Only show chunks whose url contains this substring")
parser.add_argument("--section", default=None, help="Only show chunks with this metadata.section")
parser.add_argument("--country", default=None, help="Only show chunks with this metadata.country")
parser.add_argument("--heading-stats", action="store_true", help="Print heading-distribution stats and exit")
parser.add_argument("--full", action="store_true", help="Print full page_content, no truncation")
args = parser.parse_args()

with open(args.file, "rb") as f:
    chunks = pickle.load(f)

print(f"Loaded {len(chunks)} chunks from {args.file}\n")

# ── Filters ───────────────────────────────────────────────────────────────────

filtered = chunks
if args.url:
    filtered = [c for c in filtered if args.url.lower() in c.metadata.get("url", "").lower()]
if args.section:
    filtered = [c for c in filtered if c.metadata.get("section") == args.section]
if args.country:
    filtered = [c for c in filtered if c.metadata.get("country") == args.country]

if args.url or args.section or args.country:
    print(f"After filters: {len(filtered)} chunks\n")

# ── Heading stats mode ───────────────────────────────────────────────────────

if args.heading_stats:
    null_count = sum(1 for c in filtered if c.metadata.get("heading") is None)
    heading_counter = Counter(c.metadata.get("heading") for c in filtered)
    section_counter = Counter(c.metadata.get("section") for c in filtered)

    print(f"Chunks with heading=None: {null_count} / {len(filtered)}\n")

    print("Top 15 most common headings (often reveals leftover boilerplate"
          " or cross-link patterns if a generic-sounding heading repeats a"
          " lot across different countries/pages):")
    for heading, count in heading_counter.most_common(15):
        print(f"  {count:4d}  {heading!r}")

    print("\nChunk count by section:")
    for section, count in section_counter.most_common():
        print(f"  {count:4d}  {section}")

    raise SystemExit

# ── Default: print N chunks ──────────────────────────────────────────────────

CONTENT_PREVIEW_CHARS = 300

for i, doc in enumerate(filtered[: args.n]):
    print(f"--- chunk {i} ---")
    print(f"url:      {doc.metadata.get('url')}")
    print(f"section:  {doc.metadata.get('section')}   country: {doc.metadata.get('country')}   "
          f"depth: {doc.metadata.get('depth')}")
    print(f"heading:  {doc.metadata.get('heading')!r}")
    print(f"last_mod: {doc.metadata.get('last_modified')}")

    content = doc.page_content
    if not args.full and len(content) > CONTENT_PREVIEW_CHARS:
        content = content[:CONTENT_PREVIEW_CHARS] + f"... [truncated, {len(doc.page_content)} chars total]"
    print(f"content:  {content}")
    print()

if len(filtered) > args.n:
    print(f"... {len(filtered) - args.n} more chunks not shown (use --n to see more)")