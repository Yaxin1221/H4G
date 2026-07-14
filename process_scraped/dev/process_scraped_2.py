"""
process_scraped_2.py  —  Chunk, embed, and index scraped pages into Qdrant.

Changes vs. previous version:
  - P1 #6: replaced RecursiveCharacterTextSplitter (fixed ~500-char windows)
    with heading-based chunking. Each chunk now corresponds to one heading
    section (H2, or H2 > H3) from scrape.py's `sections` field, instead of an
    arbitrary character-count slice that can cut a section in half or merge
    the tail of one topic with the head of another.
  - Oversized sections (long H2 blocks) are still split, but each split piece
    has its heading re-prepended so it never loses context.
  - Thin sections (very short H3s) are merged with the next sibling section
    in the same page so they're not indexed as a near-empty chunk.
  - FIXED BUG: removed the now-nonexistent `item.get("topics", [])` reference
    — scrape.py no longer emits a `topics` field (section is now the sole
    "what is this page about" signal, per the scraper update).
  - `section`, `country`, `depth`, and `last_modified` (P0 #2 fields) are now
    forwarded into chunk metadata alongside `countries`/`country_specific`,
    so Qdrant can filter on all of them.
  - NEW: organization-directory sections (e.g. "Organisations providing other
    support to refugees" on legal-assistance pages) get split per
    organization BEFORE thin/oversized handling. scrape.py flattens each
    page's sibling org-card <div>s into one text blob per heading, with no
    separator between one organization's contact block and the next. That
    caused real attribution bugs downstream — e.g. one org's phone number
    silently absorbing the next org's street address, because nothing in
    the chunk's text marks where org A ends and org B begins. See
    split_organization_cards() below for the detection/split logic. This is
    a chunking-layer patch, not a scrape.py fix: the ideal fix is for
    scrape.py to preserve per-card boundaries at extraction time, but until
    that's in place, this recovers the boundaries from the flattened text
    using the repeating "Website/Facebook/.../Address:/Tel:/Email:" pattern
    every org card on this site follows.
"""

import json
import pickle
import re
from langchain_core.documents import Document

# Tune these to taste — token estimate uses a rough 4 chars/token heuristic,
# good enough for deciding whether to split/merge without pulling in a
# tokenizer just for this step.
MAX_SECTION_CHARS = 3200   # ~800 tokens — split sections larger than this
MIN_SECTION_CHARS = 400    # ~100 tokens — merge sections smaller than this
SPLIT_OVERLAP_CHARS = 200  # carried between split pieces of an oversized section

# NOTE: cross-link "related pages" widget sections (e.g. "Malaysia COI",
# "Malaysia LGBTQI+ Resources") are filtered entirely upstream in scrape.py's
# extract_sections(), before they ever reach scraped_data.json. We
# deliberately do NOT re-check for them here: scrape.py also backfills the
# page's own H1 title onto any pre-heading intro content (so it isn't left
# with heading=null), and on this site H1 titles follow the same
# "{Country} {Section}" shape as real cross-link headings (e.g. "Malaysia
# Legal Assistance" the H1 vs. "Malaysia COI" the cross-link widget). Once
# that distinction collapses into the public sections shape, a heading-
# suffix check here can't tell the two apart and will wrongly drop real
# intro sections. If a future boilerplate variant slips through scrape.py's
# filtering, the fix belongs there (where the real H1-vs-cross-link
# distinction still exists), not as a guess here.


# ── Organization-card splitting ──────────────────────────────────────────────
# Detects and splits the repeating per-organization contact-card pattern
# found on directory-style sections (e.g. "Organisations providing other
# support to refugees", legal-assistance "Other Support" listings). Each
# card on this site follows the same shape:
#
#   <link labels: Website/Facebook/Instagram/Twitter, any subset/order>
#   <contact labels: Address[/Address 1/Address 2]/Tel/Phone/Fax/Email>
#   <free-text description of the organization>
#
# repeating with NO separator between one card and the next — the only
# reliable boundary is where a new run of link labels is immediately
# followed by a contact label. Plain prose never produces this exact
# adjacency (a paragraph that happens to mention "Website" in passing
# doesn't have "Address:"/"Tel:"/"Email:" glued onto it), so the pattern is
# a safe, conservative signal — see process_scraped_test cases for the
# false-positive check this was validated against.

_LINK_LABELS = r"(?:Website|Facebook|Instagram|Twitter)"
_CONTACT_LABEL = r"(?:Address(?:\s*\d+)?|Tel|Phone|Fax|E-?Mail|Email(?:\s*\(for both\))?)\s*:?"

ORG_CARD_START = re.compile(rf"(?:{_LINK_LABELS}){{1,4}}(?={_CONTACT_LABEL})")

# Require at least this many card-boundary matches before treating a section
# as a directory listing. A single match is much weaker evidence — it could
# be one legitimate contact block embedded in otherwise normal prose, which
# we don't want to "split" into a meaningless 2-piece division. Two or more
# repeating cards is the actual signature of a flattened organization list.
MIN_CARDS_TO_SPLIT = 2


def split_organization_cards(sec: dict) -> list[dict]:
    """
    If a section's text contains MIN_CARDS_TO_SPLIT or more organization
    contact-card boundaries, split it into one piece per card (each piece
    keeping the section's original heading, since all cards still belong
    under the same "Organisations providing X" heading — they're now
    separate chunks, not separate sections). Any text before the first card
    boundary (typically just the heading's own intro sentence, already
    covered by the heading prepended later) is dropped from the split
    pieces since it's not part of any specific organization's entry.

    If fewer than MIN_CARDS_TO_SPLIT boundaries are found, returns [sec]
    unchanged — this is the common case for the vast majority of sections,
    which contain ordinary prose and no directory listing at all.
    """
    text = sec["text"]
    matches = list(ORG_CARD_START.finditer(text))

    if len(matches) < MIN_CARDS_TO_SPLIT:
        return [sec]

    pieces = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        card_text = text[start:end].strip()
        if card_text:
            pieces.append({"heading": sec["heading"], "text": card_text})

    return pieces


# ── Heading-based chunking ───────────────────────────────────────────────────

def merge_thin_sections(sections: list[dict]) -> list[dict]:
    """
    Merge any section whose text is under MIN_SECTION_CHARS into the next
    section in document order. A 2-sentence H3 on its own is too thin to
    retrieve meaningfully — folding it into its neighbour gives the embedding
    more to work with. If it's the last section on the page, merge backward
    into the previous one instead.

    Heading policy on merge: the merged chunk keeps the heading of the
    section it's merging INTO (i.e. the later section in document order for
    a forward merge, the earlier one for the trailing backward merge) —
    never an `or` fallback between the two, which previously meant "whichever
    heading happens to be truthy" rather than a deliberate choice. This
    matters because scrape.py's heading-based chunking treats the heading as
    real metadata (used for cross-link filtering upstream, and prepended
    into the embedded text downstream in sections_to_documents) — a heading
    chosen by accident of truthiness rather than by position is misleading.

    NOTE: this runs on sections AFTER split_organization_cards() has already
    broken directory listings into per-organization pieces, so a short org
    card (e.g. one with a brief description) can still get merged with its
    neighbour here. That's intentional — MIN_SECTION_CHARS is a genuine
    retrieval-quality floor regardless of why a piece is short, and merging
    two adjacent organization cards together is still strictly better than
    the old behaviour of merging seven of them together with no boundary at
    all. The merge concatenates with a clear separator (see below) rather
    than the old bare " " join, so even merged cards stay distinguishable.
    """
    if not sections:
        return sections

    merged = []
    pending = None  # text+heading waiting to be prepended to the next section

    for sec in sections:
        text = sec["text"]
        if pending:
            # Forward merge: combined content lands under the LATER
            # section's heading (sec["heading"]), since that's the section
            # whose topic the reader/retriever will see this chunk filed
            # under. The earlier (pending) section's heading is dropped.
            text = pending["text"] + "\n\n" + text
            sec = {"heading": sec["heading"], "text": text}
            pending = None

        if len(sec["text"]) < MIN_SECTION_CHARS:
            pending = sec  # hold and merge into the next one
        else:
            merged.append(sec)

    if pending:
        # Trailing thin section with nothing after it — attach to the last
        # real section instead of dropping it. Backward merge: keeps the
        # PREVIOUS section's heading (only text is appended, heading is
        # untouched) — mirrors the forward-merge policy above, where the
        # merged chunk always keeps whichever heading it's logically filed
        # under in the final document order.
        if merged:
            merged[-1]["text"] += "\n\n" + pending["text"]
        else:
            merged.append(pending)  # page had only one, thin, section

    return merged


def split_oversized_section(sec: dict) -> list[dict]:
    """
    Split a section longer than MAX_SECTION_CHARS into overlapping pieces,
    re-prepending the heading to every piece so each split chunk is still
    self-describing on its own (important once it's separated from its
    siblings inside the vector store).
    """
    text = sec["text"]
    heading = sec["heading"]

    if len(text) <= MAX_SECTION_CHARS:
        return [sec]

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + MAX_SECTION_CHARS, len(text))
        piece_text = text[start:end]
        pieces.append({"heading": heading, "text": piece_text})
        if end == len(text):
            break
        start = end - SPLIT_OVERLAP_CHARS

    return pieces


def sections_to_documents(item: dict) -> list[Document]:
    """
    Convert one scraped page's `sections` list into LangChain Documents,
    one per (card-split, merged, possibly split) heading section, each
    carrying the page-level metadata plus its own heading breadcrumb.
    """
    raw_sections = item.get("sections", [])

    if not raw_sections:
        # Fallback for pages where scrape.py's extract_sections() found no
        # H1-H6 structure at all (no heading, no paragraph text under
        # <main>) — should be rare now that extract_sections() backfills the
        # page's H1 onto any pre-heading content rather than returning
        # heading=None; an empty `sections` list now mainly means the page
        # genuinely has nothing to index. `content` is the raw flat text
        # WITHOUT scrape.py's boilerplate/cross-link filtering applied
        # (that filtering happens inside extract_sections(), which produced
        # nothing here), so this fallback is strictly dirtier than the
        # normal path — used only to avoid silently dropping the page.
        content = item.get("content", "").strip()
        if not content:
            return []
        fallback_heading = item.get("title") or None
        raw_sections = [{"heading": fallback_heading, "text": content}]

    # Split organization-directory sections per-org BEFORE thin/oversized
    # handling, so a flattened multi-org section never reaches
    # merge_thin_sections/split_oversized_section as one undivided blob.
    card_split_sections = []
    for sec in raw_sections:
        card_split_sections.extend(split_organization_cards(sec))

    merged = merge_thin_sections(card_split_sections)

    final_sections = []
    for sec in merged:
        final_sections.extend(split_oversized_section(sec))

    documents = []
    for sec in final_sections:
        heading = sec["heading"]
        text = sec["text"]
        if not text.strip():
            continue

        # Prepend the heading breadcrumb to the chunk text itself — this is
        # what gets embedded, so the section's place in the page is part of
        # what the retriever matches against, not just sitting in metadata.
        page_content = f"{heading}\n{text}" if heading else text

        documents.append(Document(
            page_content=page_content,
            metadata={
                "title": item["title"],
                "url": item["url"],
                "heading": heading,
                # P0 #2 fields
                "section": item.get("section"),
                "country": item.get("country"),
                "depth": item.get("depth"),
                "last_modified": item.get("last_modified"),
                # broader content-mention signals
                "countries": item.get("countries", []),
                "country_specific": item.get("country_specific", False),
            },
        ))

    return documents


def main():
    # Imported here rather than at module level so this module's chunking
    # logic (sections_to_documents, split_organization_cards, etc.) can be
    # imported and unit-tested without requiring the embedding model or
    # Qdrant client to be installed/available.
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_qdrant import QdrantVectorStore
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, VectorParams

    # ── 1. Load scraped JSON ─────────────────────────────────────────────────
    print("Loading scraped_data.json...")
    with open("scraped_data.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = []
    for item in data:
        chunks.extend(sections_to_documents(item))

    print(f"Loaded {len(data)} pages -> {len(chunks)} heading-based chunks.")

    # ── 2. Save chunks for BM25 ───────────────────────────────────────────────
    print("Saving chunks.pkl for BM25 retriever...")
    with open("chunks.pkl", "wb") as f:
        pickle.dump(chunks, f)

    # ── 3. Embedding model ────────────────────────────────────────────────────
    print("Loading embedding model (BAAI/bge-base-en-v1.5)...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )

    # ── 4. Build persistent Qdrant DB ─────────────────────────────────────────
    print("Building Qdrant vector DB...")
    client = QdrantClient(path="./qdrant_db")
    sample_vector = embedding_model.embed_query("test")
    dim = len(sample_vector)

    # Delete existing collection if it exists, then recreate fresh
    if client.collection_exists("rag_collection"):
        print("Dropping existing rag_collection...")
        client.delete_collection("rag_collection")

    client.create_collection(
        collection_name="rag_collection",
        vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
    )

    vector_db = QdrantVectorStore(
        client=client,
        collection_name="rag_collection",
        embedding=embedding_model,
    )

    vector_db.add_documents(chunks)

    print("Done! qdrant_db/ and chunks.pkl written.")


if __name__ == "__main__":
    main()