import requests
from bs4 import BeautifulSoup
import time
import json

SITEMAP_URL = "https://rightsinexile.org/page-sitemap.xml" 
MAX_PAGES = 1000

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
}

def clean_text(text):
    return " ".join(text.split())

def extract_content(soup):
    # Remove unwanted elements
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    # Find the main container
    main = soup.find("main") or soup.find("article") or soup.body
    
    if not main: 
        return None

    title = soup.title.string.strip() if soup.title else ""
    headings = [h.get_text(strip=True) for h in main.find_all(["h1", "h2", "h3"])]
    paragraphs = [p.get_text(strip=True) for p in main.find_all("p")]
    
    content = "\n".join(paragraphs)

    return {
        "title": title,
        "headings": headings,
        "content": clean_text(content)
    }

# 1. Fetch the single sitemap
print(f"Fetching sitemap from {SITEMAP_URL}...")
sitemap_response = requests.get(SITEMAP_URL, headers=HEADERS, timeout=10)

# Parsing as XML is generally more reliable for sitemaps
sitemap_soup = BeautifulSoup(sitemap_response.text, "xml") 

# Extract all <loc> tags directly into our list
target_urls = [loc.get_text(strip=True) for loc in sitemap_soup.find_all("loc")]

print(f"Found {len(target_urls)} URLs. Starting scrape...")

results = []

# 2. Loop through the URLs and scrape
for url in target_urls[:MAX_PAGES]:
    try:
        print(f"Scraping: {url}")
        response = requests.get(url, headers=HEADERS, timeout=10)
        
        if 'text/html' not in response.headers.get('Content-Type', ''):
            print(" -> Skipping: Not an HTML page.")
            continue

        soup = BeautifulSoup(response.text, "html.parser")
        data = extract_content(soup)
        
        if data:
            data["url"] = url
            results.append(data)

        time.sleep(0.5)

    except Exception as e:
        print(f" -> Error scraping {url}: {e}")

# 3. Save results
with open("scraped_data.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nDone. Successfully scraped {len(results)} pages.")