### Scraper versions

One evolving scraper, forking in two directions at the end:
`scrape.py -> scrape_2.py -> scrape_3.py -> (scrape_4.py | scrape_3_only_core_info.py)`

| File | Path | Relationship | What it adds |
|---|---|---|---|
| `scrape.py` | `scraping/dev/scrape.py` | Sean's original version | Basic sitemap scrape with keyword-based topic tagging. No exclude list, no URL-derived section taxonomy. → writes `scraped_data.json` |
| `scrape_2.py` | `scraping/dev/scrape_2.py` | Rewrite of `scrape.py` | Fixes a real bug (`extract_countries` was scanning URL-slug words instead of page text), drops keyword tagging in favor of a URL-path-derived `section` field, adds `EXCLUDE_PATTERNS` (noise-page skip list), `depth`, `last_modified` (from sitemap `<lastmod>`), singular `country` field. → still writes `scraped_data.json`, overwriting v1's output |
| `scrape_3.py` | `scraping/dev/scrape_3.py` | Builds on `scrape_2` | Adds link preservation: `get_text_with_links()` renders `<a href>` as inline `[label](url)` instead of silently dropping it (also fixes a word-fusion bug where adjacent inline tags lost their space). Adds a page-level `links` list (`{label, url, heading}`) for cross-referencing directory-style org listings. → writes `scraped_data_2.json` |
| `scrape_4.py` | `scraping/dev/scrape_4.py` | Fork A, off `scrape_3` | Fixes Elementor accordion/toggle widgets (used on pages like `/case-law/`): entry titles rendered as `<a class="elementor-toggle-title">` rather than real headings were invisible to section detection, so each entry's name got merged into unrelated prose with no link to its own "click here" link. Now treated as a heading boundary. → still writes `scraped_data_2.json` (meant to supersede `scrape_3`) |
| `scrape_3_only_core_info.py` | `scraping/scrape_3_only_core_info.py` | Fork B, off `scrape_3` (does **not** include `scrape_4`'s toggle fix) | Narrows scope: `CORE_BLOCKS_ONLY` include-list restricts scraping to just the 3 per-country blocks (coi / legal-assistance / sogi) instead of the old exclude-list approach. Adds an `exists` field — this site returns HTTP 200 with a "This page does not exist...yet!" placeholder body for unpublished pages instead of a real 404, so existence is detected by scanning rendered text. → writes `scraped_data_core.json` |
| `scrape_single.py` | `scraping/dev/scrape_single.py` | Test harness, not a scraper version | `exec()`s `scrape_3.py`'s function definitions and runs `extract_content()` against one hardcoded URL, to sanity-check extraction before a full run. Note: it's hardcoded to `scrape_3.py`, so it doesn't reflect `scrape_4`'s or `scrape_3_only_core_info`'s fixes — it's stale relative to both forks. |

**Note:** `scrape_4` and `scrape_3_only_core_info` are siblings, not a chain — each has a fix the other lacks (toggle-title handling vs. core-block filtering + existence check). Merge both improvements into one scraper before relying on either as the canonical version going forward.

scrape_single.py is used to run one url with a chosen script for fast testing