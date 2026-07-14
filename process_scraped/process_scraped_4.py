"""
process_scraped_4.py  —  Chunk, embed, and index scraped pages into Qdrant.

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
  - NEW: scrape.py now emits a page-level `links` field (every <a href>
    found in main content, tagged with the section heading it falls under)
    alongside markdown-style "[label](url)" links already inlined into
    `sections`/`content` text. This module cross-references that list
    against each split organization card's text (_match_links_to_card()) to
    attach a structured "organization_links" metadata field per chunk — so
    e.g. a Church Asylum chunk's metadata lists only Church Asylum's own
    Website/Email links, not a neighboring organization's, independent of
    whatever the prose text says. Carried through merge_thin_sections() and
    split_oversized_section() so a merged or oversized-split chunk still
    reports the right (possibly combined) link set.
  - FIXED BUG: in the no-sections fallback, `item.get("content", "")` only
    substitutes the default when the "content" key is MISSING, not when
    it's present and explicitly None. scrape.py legitimately emits
    content=None (alongside title=None, sections=[], links=[]) for pages
    it already knows don't exist (exists=False — e.g. a country's LGBTQI
    resources page that was never published). Those rows are kept
    end-to-end on purpose, for accounting/visibility, rather than filtered
    out in scrape.py. So this layer — the one that actually tries to call
    .strip() on the value — has to be the one that tolerates None
    gracefully: `item.get("content") or ""` coerces both "missing key" and
    "key present but None" to "", instead of crashing on the latter. We
    also log a one-line skip notice when this happens so exists=False rows
    are visible in the run output rather than disappearing silently.
"""

import json
import pickle
import re
from pathlib import Path

from langchain_core.documents import Document

# Repo root, so qdrant_db always lands in the same place the live chatbot
# reads it from (chatbot_server_4.py), regardless of the cwd this script
# happens to be invoked from.
REPO_ROOT = Path(__file__).resolve().parent.parent

# chunks.pkl lives alongside this script (process_scraped/), which is also
# where chatbot_server_4.py loads it from — same cwd-independence reasoning
# as REPO_ROOT above.
CHUNKS_PATH = Path(__file__).resolve().parent / "chunks.pkl"

# Tune these to taste — token estimate uses a rough 4 chars/token heuristic,
# good enough for deciding whether to split/merge without pulling in a
# tokenizer just for this step.
MAX_SECTION_CHARS = 3200   # ~800 tokens — split sections larger than this
MIN_SECTION_CHARS = 400    # ~100 tokens — merge sections smaller than this
SPLIT_OVERLAP_CHARS = 200  # carried between split pieces of an oversized section

# NOTE: cross-link "related pages" widget sections (e.g. "Malaysia COI",
# "Malaysia LGBTQI+ Resources") are filtered entirely upstream in scrape.py's
# extract_sections(), before they ever reach scraped_data_2.json. We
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
#
# Link labels may appear bare ("Website") or markdown-wrapped
# ("[Website](https://...)"), depending on whether the underlying page was
# scraped before or after scrape.py's get_text_with_links() change started
# preserving hrefs. _LINK_LABEL_UNIT matches either form so this splitter
# keeps working on both old and freshly re-scraped data without needing a
# full re-scrape + re-chunk before this fix takes effect.
_LINK_LABEL_WORD = r"(?:Website|Facebook|Instagram|Twitter)"
_LINK_LABEL_UNIT = rf"(?:\[{_LINK_LABEL_WORD}\]\([^)]*\)|{_LINK_LABEL_WORD})"
_CONTACT_LABEL = r"(?:Address(?:\s*\d+)?|Tel|Phone|Fax|E-?Mail|Email(?:\s*\(for both\))?)\s*:?"

ORG_CARD_START = re.compile(rf"(?:{_LINK_LABEL_UNIT}\s*){{1,4}}(?={_CONTACT_LABEL})")

# Require at least this many card-boundary matches before treating a section
# as a directory listing. A single match is much weaker evidence — it could
# be one legitimate contact block embedded in otherwise normal prose, which
# we don't want to "split" into a meaningless 2-piece division. Two or more
# repeating cards is the actual signature of a flattened organization list.
MIN_CARDS_TO_SPLIT = 2


def _match_links_to_card(card_text: str, page_links: list[dict]) -> list[dict]:
    """
    Return the subset of page_links whose markdown rendering — "[label](url)"
    — appears verbatim inside card_text. Since scrape.py's
    get_text_with_links() (which produced card_text, by way of the
    section's text) and extract_links_from_tag() (which produced
    page_links) both derive their label/url from the exact same <a> tags,
    the markdown substring match is exact, not fuzzy — no similarity
    threshold or heuristic needed.

    This is how organization cards get their structured contact fields:
    after split_organization_cards() divides a flattened directory section
    into per-organization text spans, this function figures out which of
    the page's links actually fall inside each specific span, so e.g.
    Church Asylum's card only picks up its own Website/Email links and not
    a neighboring organization's.
    """
    matched = []
    for link in page_links:
        markdown = f"[{link['label']}]({link['url']})" if link["label"] else link["url"]
        if markdown in card_text:
            matched.append({"label": link["label"], "url": link["url"]})
    return matched


def split_organization_cards(sec: dict, page_links: list[dict] | None = None) -> list[dict]:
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

    If page_links is provided (the page-level `links` list from scrape.py,
    pre-filtered by the caller to this section's heading), each resulting
    piece gets a "links" key: the subset of page_links that fall inside
    that piece's text span, via _match_links_to_card(). This is the
    structured-metadata counterpart to the markdown links already inlined
    in the text — see module docstring's "NEW" entry on links.
    """
    text = sec["text"]
    matches = list(ORG_CARD_START.finditer(text))

    if len(matches) < MIN_CARDS_TO_SPLIT:
        if page_links is not None:
            return [{**sec, "links": _match_links_to_card(text, page_links)}]
        return [sec]

    pieces = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        card_text = text[start:end].strip()
        if card_text:
            piece = {"heading": sec["heading"], "text": card_text}
            if page_links is not None:
                piece["links"] = _match_links_to_card(card_text, page_links)
            pieces.append(piece)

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

    If a piece carries a "links" key (from split_organization_cards()), it's
    preserved through the merge by concatenating both pieces' link lists —
    a merged chunk covering two organizations should report both
    organizations' links, not just the surviving piece's.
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
            merged_links = pending.get("links", []) + sec.get("links", [])
            new_sec = {"heading": sec["heading"], "text": text}
            if "links" in pending or "links" in sec:
                new_sec["links"] = merged_links
            sec = new_sec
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
            if "links" in pending or "links" in merged[-1]:
                merged[-1]["links"] = merged[-1].get("links", []) + pending.get("links", [])
        else:
            merged.append(pending)  # page had only one, thin, section

    return merged


def split_oversized_section(sec: dict) -> list[dict]:
    """
    Split a section longer than MAX_SECTION_CHARS into overlapping pieces,
    re-prepending the heading to every piece so each split chunk is still
    self-describing on its own (important once it's separated from its
    siblings inside the vector store).

    If sec carries a "links" key, every resulting piece gets the SAME full
    links list rather than trying to figure out which links fall in which
    character range — a raw character-offset split (unlike the card-boundary
    split above) doesn't track link positions, so this is intentionally
    conservative: a piece may end up listing a link that isn't actually
    quoted in its own slice of text, which is harmless (it's just metadata,
    not displayed as the literal answer text) and much safer than silently
    dropping a real link because the character cut landed in the wrong
    place.
    """
    text = sec["text"]
    heading = sec["heading"]
    links = sec.get("links")

    if len(text) <= MAX_SECTION_CHARS:
        return [sec]

    pieces = []
    start = 0
    while start < len(text):
        end = min(start + MAX_SECTION_CHARS, len(text))
        piece_text = text[start:end]
        piece = {"heading": heading, "text": piece_text}
        if links is not None:
            piece["links"] = links
        pieces.append(piece)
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
    page_links = item.get("links", [])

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
        #
        # `item.get("content") or ""` (not `.get("content", "")`) because
        # scrape.py legitimately emits content=None for pages it already
        # knows don't exist (exists=False — e.g. a country's LGBTQI page
        # that was never published, alongside title=None/sections=[]/
        # links=[]). `.get(key, default)` only substitutes default when the
        # key is MISSING, not when it's present and None, so the
        # plain-default form still crashed on .strip() for these rows. We
        # deliberately don't filter exists=False rows out upstream in
        # scrape.py — they're kept everywhere else in the pipeline for
        # visibility/accounting — so this layer has to be the one that
        # tolerates them gracefully and still returns [] (zero chunks),
        # which is the correct outcome for a page with nothing to index.
        content = (item.get("content") or "").strip()
        if not content:
            if not item.get("exists", True):
                print(f"  [skip] {item['url']} — exists=False, no content to index")
            return []
        fallback_heading = item.get("title") or None
        raw_sections = [{"heading": fallback_heading, "text": content}]

    # Split organization-directory sections per-org BEFORE thin/oversized
    # handling, so a flattened multi-org section never reaches
    # merge_thin_sections/split_oversized_section as one undivided blob.
    # page_links is filtered down to just this section's heading before
    # being handed to the splitter, since a card should only ever be
    # matched against links that scrape.py recorded under the same heading
    # — this avoids a pathological cross-section false match where one
    # section's link text happens to also appear as a substring in another
    # section's card text.
    card_split_sections = []
    for sec in raw_sections:
        sec_links = [link for link in page_links if link.get("heading") == sec["heading"]]
        card_split_sections.extend(split_organization_cards(sec, page_links=sec_links))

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
                # Structured per-organization contact links, where this
                # chunk is an organization-directory card (empty list for
                # ordinary prose chunks that never went through
                # split_organization_cards(), or that had no <a> tags).
                "organization_links": sec.get("links", []),
                # Whether scrape.py confirmed this page actually exists
                # (vs. a 404 / never-published placeholder row — see the
                # exists=False fallback above). Defaults to True for older
                # scraped data that predates this field, since absence of
                # the field is not evidence the page doesn't exist. In
                # practice, exists=False rows never reach this point at all
                # (they're caught by the `if not content: return []` guard
                # above before any Document is built), so every real chunk
                # in chunks.pkl/Qdrant should always carry exists=True.
                # This field exists as a defensive/grounding signal for
                # chatbot.py: if a chunk somehow IS exists=False (e.g. a
                # future scrape.py change stops filtering content early),
                # downstream retrieval/answer logic can detect and exclude
                # it explicitly rather than silently treating it as real.
                "exists": item.get("exists", True),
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
    print("Loading scraped_data_core.json...")
    with open("scraped_data_core.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    chunks = []
    for item in data:
        chunks.extend(sections_to_documents(item))

    print(f"Loaded {len(data)} pages -> {len(chunks)} heading-based chunks.")

    # ── 2. Save chunks for BM25 ───────────────────────────────────────────────
    print("Saving chunks.pkl for BM25 retriever...")
    with open(CHUNKS_PATH, "wb") as f:
        pickle.dump(chunks, f)

    # ── 3. Embedding model ────────────────────────────────────────────────────
    print("Loading embedding model (BAAI/bge-base-en-v1.5)...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )

    # ── 4. Build persistent Qdrant DB ─────────────────────────────────────────
    print("Building Qdrant vector DB...")
    client = QdrantClient(path=str(REPO_ROOT / "qdrant_db"))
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

    print(f"Done! qdrant_db/ and {CHUNKS_PATH} written.")


if __name__ == "__main__":
    main()