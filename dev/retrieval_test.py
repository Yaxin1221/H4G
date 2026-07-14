"""
retrieval_repl.py — interactive test harness for the retrieval pipeline.

Loads the same embedding model, BM25 chunks, Qdrant store, and reranker as
chatbot.py, then drops you into a loop where you type a query and a single
LLM call both (a) rewrites it into a short keyword-rich search query and
(b) classifies it into zero or more of the seven real `section` values
found in chunks.pkl (coi, legal-assistance, sogi, special-issues,
self-help-kits, legal-resources, interpreter-training). The classified
sections are then applied as a Qdrant metadata filter (OR'd together) before
retrieval, so you see results the way chatbot.py's /session/message would
actually filter them — without ever calling the expensive answer-generation
LLM, and without going through the intake flow's extract_country_and_topics.

The rewrite+classify call is cheap (~1 short call, max_tokens=160) compared
to full answer generation, so this is a reasonable token cost for testing
retrieval against realistic queries and realistic section filters.

Requires INFOMANIAK_API_KEY and INFOMANIAK_PRODUCT_ID env vars to be set,
since the rewrite/classify step calls Infomaniak/Apertus (skip with
--no-rewrite if you don't have these set).

Usage:
    python retrieval_repl.py
    python retrieval_repl.py --country germany
    python retrieval_repl.py --section legal-assistance   # pin one section, ignore LLM classification
    python retrieval_repl.py --no-rewrite                  # raw query, no rewrite, no section filter

Then at the prompt, type a query and hit enter. Type 'quit' or 'exit' (or
Ctrl-D) to stop.
"""

import argparse
import json
import os
import pickle
import sys

import httpx
import tiktoken

from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter


# ── Section taxonomy ──────────────────────────────────────────────────────────
# Confirmed against the actual chunks.pkl metadata (single string field per
# chunk, hyphenated, lowercase). Chunks with no section (e.g. the homepage)
# have section=None and are excluded by any section filter.
VALID_SECTIONS: list[str] = [
    "coi",
    "legal-assistance",
    "sogi"
]


# ── Infomaniak / Apertus API client (rewrite + section classification) ───────

REWRITE_SYSTEM = (
    "You are a search query optimizer and content classifier for a legal "
    "asylum resource database. Output only valid JSON, no markdown, no "
    "explanation."
)

_SECTIONS_BLOCK = "\n".join(f"  - {s}" for s in VALID_SECTIONS)

REWRITE_USER_TEMPLATE = f"""\
Read the user's message below and do two things:

1. REWRITE it as a short, keyword-rich search query for a legal asylum
   resource database.

2. SECTIONS — choose one or more sections from this exact list that the
   message's content is about. Choose ALL that clearly apply (a query can
   span multiple sections, e.g. a question about LGBTQ asylum conditions in
   a specific country touches both 'sogi' and 'coi'). If nothing matches,
   output an empty list.
{_SECTIONS_BLOCK}

Respond ONLY with a JSON object on a single line, like this:
{{{{"query": "legal aid asylum application Germany", "sections": ["legal-assistance"]}}}}

No explanation, no markdown, no extra keys.

User message: {{question}}
"""


def get_infomaniak_config() -> tuple[str, dict]:
    api_key = os.environ.get("INFOMANIAK_API_KEY")
    product_id = os.environ.get("INFOMANIAK_PRODUCT_ID")
    if not api_key:
        sys.exit("ERROR: INFOMANIAK_API_KEY environment variable is not set.")
    if not product_id:
        sys.exit("ERROR: INFOMANIAK_PRODUCT_ID environment variable is not set.")
    base_url = f"https://api.infomaniak.com/2/ai/{product_id}/openai/v1"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    return base_url, headers


INFOMANIAK_MODEL = "swiss-ai/Apertus-70B-Instruct-2509"


def count_tokens_estimate(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def call_infomaniak(base_url: str, headers: dict, system_prompt: str, user_prompt: str, max_tokens: int = 128) -> str:
    full_prompt = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
    estimated = count_tokens_estimate(full_prompt)
    print(f"[Token Preview] ~{estimated} tokens (tiktoken) → {INFOMANIAK_MODEL}")

    payload = {
        "model": INFOMANIAK_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    response = httpx.post(f"{base_url}/chat/completions", headers=headers, json=payload, timeout=60.0)
    response.raise_for_status()
    data = response.json()

    answer = data["choices"][0]["message"]["content"]
    input_tokens = data["usage"]["prompt_tokens"]
    output_tokens = data["usage"]["completion_tokens"]
    print(f"[Tokens] input={input_tokens} | output={output_tokens} | total={input_tokens + output_tokens}")
    return answer


def rewrite_query(base_url: str, headers: dict, question: str) -> tuple[str, list[str]]:
    """
    Single LLM call that both rewrites the query into keywords and classifies
    it into zero or more sections. Falls back to (raw question, []) on any
    parse failure, so a malformed LLM response never crashes the REPL — it
    just means no section filter gets applied for that turn.
    """
    raw = ""
    try:
        raw = call_infomaniak(
            base_url,
            headers,
            system_prompt=REWRITE_SYSTEM,
            user_prompt=REWRITE_USER_TEMPLATE.format(question=question),
            max_tokens=160,
        ).strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)

        query = parsed.get("query") or question
        sections = [s for s in parsed.get("sections", []) if s in VALID_SECTIONS]
        return query, sections
    except Exception as exc:
        print(f"[rewrite_query] failed: {exc}  raw={raw!r}")
        return question, []


def build_retriever(
    vector_db: QdrantVectorStore,
    all_chunks: list,
    reranker: CrossEncoderReranker,
    country: str | None,
    sections: list[str],
) -> ContextualCompressionRetriever:
    must_conditions = []

    if country:
        must_conditions.append({
            "key": "metadata.countries",
            "match": {"value": country.lower()},
        })

    if sections:
        section_conditions = [
            {"key": "metadata.section", "match": {"value": s}}
            for s in sections
        ]
        must_conditions.append({"should": section_conditions})

    search_kwargs: dict = {"k": 8}
    if must_conditions:
        search_kwargs["filter"] = Filter(must=must_conditions)

    dense = vector_db.as_retriever(search_kwargs=search_kwargs)

    bm25 = BM25Retriever.from_documents(all_chunks)
    bm25.k = 8

    ensemble = EnsembleRetriever(
        retrievers=[bm25, dense],
        weights=[0.4, 0.6],
    )

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble,
    )


def retrieve_and_print(retriever: ContextualCompressionRetriever, query: str) -> None:
    ensemble: EnsembleRetriever = retriever.base_retriever
    bm25_retriever = ensemble.retrievers[0]
    dense_retriever = ensemble.retrievers[1]

    bm25_docs = bm25_retriever.invoke(query)
    dense_docs = dense_retriever.invoke(query)

    print(f"\n  BM25 ({len(bm25_docs)} docs):")
    for i, doc in enumerate(bm25_docs):
        print(f"    [{i + 1:2d}] {doc.metadata.get('url', 'NO URL')}")

    print(f"\n  QDRANT ({len(dense_docs)} docs):")
    for i, doc in enumerate(dense_docs):
        print(f"    [{i + 1:2d}] {doc.metadata.get('url', 'NO URL')}")

    pre_rerank_docs = ensemble.invoke(query)
    print(f"\n  ENSEMBLE after merging ({len(pre_rerank_docs)} docs):")
    for i, doc in enumerate(pre_rerank_docs):
        print(f"    [{i + 1:2d}] {doc.metadata.get('url', 'NO URL')}")

    docs = retriever.invoke(query)
    print(f"\n  POST-RERANK top {len(docs)} (final result):")
    for i, doc in enumerate(docs):
        url = doc.metadata.get("url", "NO URL")
        text = doc.page_content.strip()
        print(f"\n    [{i + 1}] {url}  ({len(text)} chars)")
        print(f"        {text}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieval test REPL (LLM rewrite + section classification, no answer generation)")
    parser.add_argument("--country", default=None, help="Optional country filter (e.g. germany)")
    parser.add_argument(
        "--section", default=None, choices=VALID_SECTIONS,
        help=(
            "Pin retrieval to one section for every query, overriding the "
            "LLM's per-query section classification. Useful for isolating "
            "one section's content regardless of what the rewrite step picks."
        ),
    )
    parser.add_argument(
        "--no-rewrite", action="store_true",
        help="Skip the LLM rewrite/classification step entirely and search with the raw typed query, no section filter.",
    )
    args = parser.parse_args()

    infomaniak_base_url = None
    infomaniak_headers = None
    if not args.no_rewrite:
        infomaniak_base_url, infomaniak_headers = get_infomaniak_config()

    print("Loading embedding model...")
    embedding_model = HuggingFaceEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )

    print("Connecting to Qdrant DB...")
    qdrant_client = QdrantClient(path="./qdrant_db")
    vector_db = QdrantVectorStore(
        client=qdrant_client,
        collection_name="rag_collection",
        embedding=embedding_model,
    )

    print("Loading BM25 chunks...")
    with open("chunks.pkl", "rb") as f:
        all_chunks = pickle.load(f)

    print("Loading reranker model...")
    reranker_model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
    reranker = CrossEncoderReranker(model=reranker_model, top_n=4)

    # When --section is pinned, or rewrite is off, the filter never changes
    # across queries, so the retriever can be built once upfront. Otherwise
    # (rewrite on, no pinned section) the LLM classifies sections fresh per
    # query, so the retriever is rebuilt inside the loop with that query's
    # sections.
    static_filter = args.no_rewrite or args.section is not None
    fixed_sections = [args.section] if args.section else []
    retriever = None
    if static_filter:
        retriever = build_retriever(vector_db, all_chunks, reranker, args.country, fixed_sections)

    print("\nRetrieval REPL ready.")
    if args.no_rewrite:
        print("Query rewrite: OFF (raw typed text goes straight to retrieval, no section filter)")
    elif args.section:
        print(f"Query rewrite: ON, but section pinned to {args.section!r} (LLM classification ignored)")
    else:
        print("Query rewrite: ON (LLM call to Apertus classifies sections per query — small token cost)")
    if args.country:
        print(f"Country filter: {args.country!r}")
    print("Type a query and press Enter. Type 'quit' or 'exit' to stop.\n")

    try:
        while True:
            query = input("query> ").strip()
            if not query:
                continue
            if query.lower() in {"quit", "exit"}:
                break

            if args.no_rewrite:
                search_query = query
                active_retriever = retriever
            elif args.section:
                search_query, _ = rewrite_query(infomaniak_base_url, infomaniak_headers, query)
                print(f"  rewritten: '{query}' → '{search_query}' (section pinned: {args.section!r})")
                active_retriever = retriever
            else:
                search_query, sections = rewrite_query(infomaniak_base_url, infomaniak_headers, query)
                print(f"  rewritten: '{query}' → '{search_query}'")
                print(f"  sections:  {sections!r}")
                active_retriever = build_retriever(vector_db, all_chunks, reranker, args.country, sections)

            retrieve_and_print(active_retriever, search_query)
            print()
    except (EOFError, KeyboardInterrupt):
        pass
    finally:
        qdrant_client.close()
        print("\nClosed Qdrant client. Bye.")


if __name__ == "__main__":
    main()