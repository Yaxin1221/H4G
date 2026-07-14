# AsyLex — Legal Resource Assistant

A RAG chatbot that answers asylum/refugee legal questions, backed by content scraped from a legal-resource site and served through a retrieval + LLM pipeline.

## Pipeline

```
scraping/  →  process_scraped/  →  chatbot_server/  →  chatbot_ui/
(scrape site)  (chunk + embed)     (RAG API)            (web UI)
```

Each stage's canonical/current script lives at the top of its folder; earlier iterations are kept in that folder's `dev/` subfolder for history. See each folder's own README for a detailed version-by-version breakdown.

## Folders

- **[scraping/](scraping/README.md)** — Scrapes the target site's sitemap into structured page records (`scraped_data_core.json`), tagging each page with country/section metadata and detecting unpublished "not yet" placeholder pages. Current version: `scrape_3_only_core_info.py`.
- **[process_scraped/](process_scraped/README.md)** — Turns scraped pages into retrieval chunks: heading-based splitting, org-directory-card splitting, link attribution, and an `exists` flag for hallucination guarding. Writes `chunks.pkl` and embeds into `qdrant_db/`. Current version: `process_scraped_4.py`.
- **[chatbot_server/](chatbot_server/README.md)** — FastAPI RAG backend. Runs an intake flow (country/role/topic), then answers via hybrid BM25 + Qdrant dense retrieval, cross-encoder reranking, and an Infomaniak-hosted Apertus-70B LLM, with a no-hallucination guard for resources confirmed not to exist. Current version: `chatbot_server_4.py`.
- **[chatbot_ui/](chatbot_ui/)** — Static single-page HTML/JS frontend (`asylex-chatbot.html`) that talks to the chatbot_server API.
- **[dev/](dev/)** — Standalone debugging tools for the live pipeline: `View_chunks.py` inspects `chunks.pkl` without rerunning the pipeline; `retrieval_test.py` is an interactive REPL for testing retrieval/query-rewrite in isolation from full answer generation.
- **[url_analysis/](url_analysis/)** — One-off analysis script (`url_plot.py`) that reads scraper output and charts how many pages exist vs. are missing per core section (coi / legal-assistance / sogi).
- **qdrant_db/** — Persisted vector store data (Qdrant is the one actually used by `chatbot_server_4.py`).

## Data flow notes

- `process_scraped_4.py` expects `scraped_data_core.json` (from `scrape_3_only_core_info.py`), not the `scraped_data_2.json` produced by the `scrape_2`/`scrape_4` fork — keep the scraper and chunker in sync.
- `chatbot_server_4.py`'s no-hallucination guard depends on the `exists` metadata field added in `process_scraped_4.py` — deploy matching versions of both.
