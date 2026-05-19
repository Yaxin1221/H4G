import requests
from bs4 import BeautifulSoup
import time
import json
import logging
import re
from datetime import datetime, timezone
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

SITEMAP_URL = "https://rightsinexile.org/page-sitemap.xml"
MAX_PAGES = 10000

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}


# remove certain parts that are not relevant (very mild so far, better safe than sorry)
JUNK_PATTERNS = [
    r"^click here\b.{0,30}",
    r"^On this page\b.{0,30}",
    r"subscribe (to|for)\b.{0,30}$",
    r"sign up\b.{0,40}$",
    r"follow us\b.{0,40}$",
    r"share this\b.{0,30}$",
    r"tweet this\b.{0,30}$",
    r"^\[?pdf\]?\b.{0,20}$",
    r"^download (the|our|this)\b.{0,30}$",
    r"back to top\b.{0,30}$",
    r"cookie(s)?\b.{0,20}$",
    r"privacy policy\b.{0,30}$",
    r"If you know about relevant resources",
]
JUNK_RE = re.compile("|".join(JUNK_PATTERNS), re.IGNORECASE)


def build_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HEADERS)

    # to prevent crashing from temporary server hiccups:
    retry = Retry(
        total=3,
        backoff_factor=1,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)

    return session


def clean_text(text: str) -> str:
    return " ".join(text.split())


def is_junk_line(text: str) -> bool:
    return bool(JUNK_RE.search(text))


def is_low_quality(text: str) -> bool:
    MIN_LENGTH = 40
    MIN_WORDS = 6
    MIN_ALPHA_RATIO = 0.6

    if len(text) < MIN_LENGTH:
        return True
    if len(text.split()) < MIN_WORDS:
        return True
    if sum(c.isalpha() for c in text) / len(text) < MIN_ALPHA_RATIO:
        return True
    return False


def extract_content(soup: BeautifulSoup) -> dict | None:
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body

    if not main:
        return None

    title = soup.title.string.strip() if soup.title else ""
    headings = [h.get_text(strip=True) for h in main.find_all(["h1", "h2", "h3"])]

    paragraphs = []
    for p in main.find_all("p"):
        text = p.get_text(strip=True)
        if is_low_quality(text) or is_junk_line(text):
            continue
        paragraphs.append(text)

    if not paragraphs:
        return None

    return {
        "title": title,
        "headings": headings,
        "content": clean_text("\n".join(paragraphs))
    }


def main():
    session = build_session()

    log.info(f"Fetching sitemap from {SITEMAP_URL}...")
    try:
        sitemap_response = session.get(SITEMAP_URL, timeout=(5, 15))
        sitemap_response.raise_for_status()
    except requests.RequestException as e:
        log.error(f"Fatal: could not fetch sitemap: {e}")
        return

    sitemap_soup = BeautifulSoup(sitemap_response.text, "xml")
    target_urls = [loc.get_text(strip=True) for loc in sitemap_soup.find_all("loc")]

    if len(target_urls) > MAX_PAGES:
        log.warning(f"Found {len(target_urls)} URLs — truncating to MAX_PAGES={MAX_PAGES}")
    else:
        log.info(f"Found {len(target_urls)} URLs. Starting scrape...")

    target_urls = target_urls[:MAX_PAGES]
    results = []

    for url in target_urls:
        try:
            log.info(f"Scraping: {url}")
            response = session.get(url, timeout=(5, 15))
            response.raise_for_status()

            if 'text/html' not in response.headers.get('Content-Type', ''):
                log.info(" -> Skipping: Not an HTML page.")
                continue

            response.encoding = response.apparent_encoding
            soup = BeautifulSoup(response.text, "html.parser")
            data = extract_content(soup)

            if data:
                data["url"] = url
                data["scraped_at"] = datetime.now(timezone.utc).isoformat()
                results.append(data)

            time.sleep(0.5)

        except requests.RequestException as e:
            log.warning(f" -> Network error scraping {url}: {e}")
        except Exception as e:
            log.exception(f" -> Unexpected error scraping {url}: {e}")
            raise

    with open("scraped_data.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    log.info(f"\nDone. Successfully scraped {len(results)} pages.")


if __name__ == "__main__":
    main()
