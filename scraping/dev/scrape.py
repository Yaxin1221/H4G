"""
scrape.py  —  Rights in Exile website scraper with country + topic tagging.

Changes vs. original:
  - Fixed the TypeError by properly joining list variables into strings before concatenation.
  - Simplified extract_topics to accept a single unified text string for scanning keywords.
"""

import re
import time
import json
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse

SITEMAP_URL = "https://rightsinexile.org/page-sitemap.xml"
MAX_PAGES = 1000

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ── Country list ──────────────────────────────────────────────────────────────
ALL_COUNTRIES = [
    "afghanistan", "albania", "algeria", "andorra", "angola",
    "antigua and barbuda", "argentina", "armenia", "australia", "austria",
    "azerbaijan", "bahamas", "bahrain", "bangladesh", "barbados", "belarus",
    "belgium", "belize", "benin", "bhutan", "bolivia", "bosnia and herzegovina",
    "bosnia-herzegovina", "botswana", "brazil", "brunei", "brunei darussalam", 
    "bulgaria", "burkina faso", "burundi", "cabo verde", "cape verde", "cambodia", 
    "cameroon", "canada", "central african republic", "chad", "chile", "china", 
    "colombia", "comoros", "congo", "costa rica", "croatia", "cuba", "cyprus", 
    "czech republic", "czechia", "democratic republic of the congo", "dr congo", "drc",
    "democratic peoples republic of korea", "dprk", "north korea", "south korea",
    "denmark", "djibouti", "dominica", "dominican republic", "ecuador",
    "egypt", "el salvador", "equatorial guinea", "eritrea", "estonia",
    "eswatini", "ethiopia", "fiji", "finland", "france", "gabon", "gambia",
    "georgia", "germany", "ghana", "greece", "grenada", "guatemala", "guinea",
    "guinea-bissau", "guyana", "haiti", "honduras", "hungary", "iceland",
    "india", "indonesia", "iran", "iraq", "ireland", "israel", "italy",
    "ivory coast", "côte d'ivoire", "jamaica", "japan", "jordan", "kazakhstan",
    "kenya", "kiribati", "kuwait", "kyrgyzstan", "laos", "lao peoples democratic republic",
    "latvia", "lebanon", "lesotho", "liberia", "libya", "liechtenstein", "lithuania", 
    "luxembourg", "madagascar", "malawi", "malaysia", "maldives", "mali", "malta", 
    "marshall islands", "mauritania", "mauritius", "mexico", "micronesia", "moldova", 
    "republic of moldova", "monaco", "mongolia", "montenegro", "morocco", "mozambique", 
    "myanmar", "burma", "namibia", "nauru", "nepal", "netherlands", "new zealand", 
    "nicaragua", "niger", "nigeria", "north macedonia", "norway", "oman", "pakistan", 
    "palau", "palestine", "panama", "papua new guinea", "paraguay", "peru",
    "philippines", "poland", "portugal", "qatar", "romania", "russia",
    "rwanda", "saint kitts and nevis", "saint lucia", "saint vincent and the grenadines", 
    "saint vincent and grenadines", "samoa", "san marino", "sao tome and principe", 
    "saudi arabia", "senegal", "serbia", "seychelles", "sierra leone", "singapore", 
    "slovakia", "slovenia", "solomon islands", "somalia", "south africa", "south sudan", 
    "republic of south sudan", "spain", "sri lanka", "sudan", "suriname", "sweden", 
    "switzerland", "syria", "taiwan", "tajikistan", "tanzania", "thailand", "timor-leste", 
    "togo", "tonga", "trinidad and tobago", "tunisia", "turkiye", "turkmenistan",
    "tuvalu", "uganda", "ukraine", "united arab emirates", "uae", "united kingdom", "uk", 
    "united states", "usa", "us", "uruguay", "uzbekistan", "vanuatu", "venezuela", 
    "vietnam", "yemen", "zambia", "zimbabwe", "bosnia herzegovina", "martinique", "cote divoire", "russian federation",

    # Territories, Dependencies, and Sovereign Variations
    "american samoa", "anguilla", "aruba", "bermuda", "british virgin islands",
    "cayman islands", "channel islands", "cook islands", "faeroe islands", "faroe islands",
    "french guiana", "french polynesia", "gibraltar", "greenland", "guadeloupe", "guam",
    "holy see", "vatican", "hong kong", "hong kong sar", "hong kong s.a.r.", "isle of man",
    "macao", "macao china", "macao sar", "macao s.a.r.", "montserrat", "netherlands antilles",
    "new caledonia", "nieu", "niue", "norfolk island", "northern mariana islands",
    "pitcairn", "puerto rico", "reunion", "saint helena", "saint pierre and miquelon",
    "tokelau", "turks and caicos islands", "united states virgin islands", "us virgin islands",
    "us minor outlying islands", "wallis and futuna islands", "western sahara","timor leste",

    # Regional Classifications
    "europe", "european union", "eu", "west africa", "east africa",
    "central africa", "sub-saharan africa", "middle east", "central asia",
    "horn of africa", "great lakes region", "asia pacific", "the americas", "africa", "north america",
]

# ── Topic taxonomy ────────────────────────────────────────────────────────────
TOPIC_KEYWORDS = {
    "asylum_procedure": [
        "asylum", "asylum seeker", "asylum application", "claim", "refugee status",
        "determination", "first instance", "appeal", "asylum system",
        "protection", "persecution", "1951 convention", "refugee convention",
        "well-founded fear", "rsd", "unhcr", "self help kit", "temporary protection",
    ],
    "coi_country_of_origin": [
        "coi", "country of origin information", "coi experts", "coi resources",
        "coi database", "asylos", "expert reports", "factual information",
        "country expert", "country guidance", "ecoi.net", "refworld",
    ],
    "legal_assistance": [
        "legal aid", "legal advice", "lawyer", "solicitor", "legal representation",
        "legal support", "legal assistance", "pro bono", "law clinic",
        "casework", "legal help", "legal assistance by country", "free legal aid",
        "legal advisors", "asylex",
    ],
    "lgbtqi": [
        "sogi", "lgbtqi", "lgbt", "lgbtq", "sexual orientation", "gender identity",
        "lgbtqi+ rights", "lgbtqi resources", "specialists", "transgender", "homosexuality",
        "persecution related to sogi", "queer",
    ],
    "interpreters_and_translators": [
        "interpreter", "translator", "interpreters and translators", "interpreter training",
        "translation", "interpretation", "language support", "translators",
    ],
    "regional_human_rights": [
        "regional human rights", "human rights bodies", "court of justice",
        "inter-american", "african commission", "echr", "european court of human rights",
        "human rights courts", "complaints", "legal instruments",
    ],
    "detention": [
        "detention", "detained", "immigration removal centre", "irc",
        "immigration detention", "deport", "deportation", "removal",
        "bail", "detained",
    ],
    "housing": [
        "housing", "accommodation", "shelter", "homeless", "eviction",
        "dispersal", "asylum support", "section 4", "section 95",
        "nass", "temporary accommodation",
    ],
    "mental_health": [
        "mental health", "trauma", "psychological", "counselling",
        "therapy", "wellbeing", "well-being", "ptsd", "stress",
        "depression", "anxiety", "psychosocial",
    ],
    "family_reunification": [
        "family reunion", "family reunification", "sponsor", "spouse",
        "dependent", "leave to remain", "join family",
    ],
    "work_and_education": [
        "work", "employment", "right to work", "education", "school",
        "university", "college", "training", "volunteering",
        "permission to work",
    ],
    "healthcare": [
        "health", "healthcare", "nhs", "medical", "doctor", "hospital",
        "prescription", "treatment", "gp", "primary care",
    ],
    "statelessness": [
        "stateless", "statelessness", "nationality", "citizenship",
        "no nationality", "undocumented",
    ],
    "unaccompanied_minors": [
        "unaccompanied", "minor", "child", "children", "uasc",
        "looked after", "social services", "age dispute", "child protection",
    ],
    "organisations_directory": [
        "organisation", "organization", "ngo", "charity", "support group",
        "helpline", "directory", "find help", "resource", "resource hub",
    ],
}


# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    return " ".join(text.split())

def extract_words_from_url(url: str) -> list:
    parsed_url = urlparse(url)
    path = parsed_url.path
    words = re.findall(r"[a-z0-9]+", path.lower())
    return words


def extract_countries(text: str) -> list[str]:
    """Return sorted list of country names mentioned in text."""
    lower = text.lower()
    found = []
    for country in ALL_COUNTRIES:
        pattern = r"\b" + re.escape(country) + r"\b"
        if re.search(pattern, lower):
            found.append(country)
    return sorted(set(found))


def extract_topics(text: str) -> list[str]:
    """Return list of topic tags based on keyword presence within a text block."""
    haystack = text.lower()
    topics = []
    for topic, keywords in TOPIC_KEYWORDS.items():
        if any(kw in haystack for kw in keywords):
            topics.append(topic)
    return topics


def extract_content(url: str, soup: BeautifulSoup) -> dict | None:
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body
    if not main:
        return None

    title = soup.title.string.strip() if soup.title else ""
    headings = [h.get_text(strip=True) for h in main.find_all(["h1", "h2", "h3"])]
    paragraphs = [p.get_text(strip=True) for p in main.find_all("p")]
    content = clean_text("\n".join(paragraphs))
    url_words = extract_words_from_url(url)

    countries = extract_countries(" ".join(url_words))
    country_specific = False
    if countries:
        country_specific = True
    topics = extract_topics(" ".join(url_words)) # FIXED: Pass unified string directly

    return {
        "title": title,
        "headings": headings,
        "content": content,
        "countries": countries,
        "country_specific": country_specific,   
        "topics": topics,         
    }


# ── Main scrape loop ──────────────────────────────────────────────────────────

print(f"Fetching sitemap from {SITEMAP_URL}...")
sitemap_response = requests.get(SITEMAP_URL, headers=HEADERS, timeout=10)
sitemap_soup = BeautifulSoup(sitemap_response.text, "xml")
target_urls = [loc.get_text(strip=True) for loc in sitemap_soup.find_all("loc")]
print(f"Found {len(target_urls)} URLs. Starting scrape...")

results = []

for url in target_urls[:MAX_PAGES]:
    try:
        print(f"Scraping: {url}")
        response = requests.get(url, headers=HEADERS, timeout=10)

        if "text/html" not in response.headers.get("Content-Type", ""):
            print("  -> Skipping: Not HTML.")
            continue

        soup = BeautifulSoup(response.text, "html.parser")
        data = extract_content(url, soup)

        if data:
            data["url"] = url
            results.append(data)
            print(
                f"  -> OK | countries: {data['countries'][:3]} | topics: {data['topics'][:3]}"
            )

        time.sleep(0.1)

    except Exception as e:
        print(f"  -> Error scraping {url}: {e}")

with open("scraped_data.json", "w", encoding="utf-8") as f:
    json.dump(results, f, indent=2, ensure_ascii=False)

print(f"\nDone. Scraped {len(results)} pages → scraped_data.json")