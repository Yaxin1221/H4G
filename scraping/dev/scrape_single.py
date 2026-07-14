"""
scrape_single.py — Test scrape.py's extraction logic on one URL.

Run this before kicking off the full ~790-page scrape, to sanity check
section detection, boilerplate filtering, and country/section tagging
against a real page.

Usage:
    python test_single_url.py
"""

import requests
from bs4 import BeautifulSoup

# Pull everything from scrape.py up to the main loop, so we get all the
# helper functions (extract_content, extract_sections, is_boilerplate, etc.)
# without re-running the full sitemap fetch + scrape loop.
exec(open("scrape_3.py").read().split("# ── Main scrape loop")[0])

TEST_URL = "https://rightsinexile.org/legal-assistance-by-country/luxembourg-legal-assistance/"

print(f"Fetching: {TEST_URL}\n")
response = requests.get(TEST_URL, headers=HEADERS, timeout=10)
print(f"Status: {response.status_code}")

if response.status_code != 200:
    print("Non-200 response — stopping. Body:")
    print(response.text[:500])
else:
    soup = BeautifulSoup(response.text, "html.parser")
    data = extract_content(TEST_URL, soup, last_modified=None)

    if data is None:
        print("extract_content() returned None — no <main>/<article>/<body> found.")
    else:
        data["url"] = TEST_URL
        print(
            f"\n  -> OK | section: {data['section']} | depth: {data['depth']} | "
            f"country: {data['country']} | sections: {len(data['sections'])}\n"
        )
        print_debug_preview(data)