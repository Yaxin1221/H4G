"""
scrape_3_only_core.py  —  Rights in Exile website scraper with country + section tagging.

Changes vs. previous version:
  - FIXED BUG: extract_countries was being run against the URL slug words
    instead of the page content. Now it scans title + headings + content
    (the actual text), with the URL slug used separately for the single
    canonical `country` field (since slugs are a clean, low-noise signal
    for that).
  - Added EXCLUDE_PATTERNS to skip noise pages before fetching them at all.
  - Added section classification (P0 #2): derives `section` from the URL path,
    including manual overrides for the 4 orphan regional human-rights guides
    that live at root level but belong under legal-resources. `section` is
    now the sole signal for what a page is about — topic-keyword tagging has
    been removed since the URL-derived section taxonomy already covers it.
  - Added `depth` (number of path segments) derived from the URL.
  - Added `last_modified` by parsing <lastmod> from the sitemap instead of
    only pulling <loc>.
  - Added `country` (singular, normalized) for chunk metadata, on top of the
    existing `countries` (plural, all mentions) list — slug-derived country is
    the more reliable single value for filtering.
  - NEW — link preservation: body text was being extracted with
    tag.get_text(strip=True), which silently discards every <a href="...">
    target. On directory-style pages (e.g. "Organisations providing other
    support to refugees" on legal-assistance pages), each organization's
    Website/Facebook/Email links were vanishing entirely, leaving only the
    bare label words ("WebsiteFacebookInstagramTwitter...") with no way to
    recover which URL belonged to which label. get_text_with_links() walks
    each tag's children and renders <a href="URL">label</a> as
    "[label](URL)" markdown syntax inline, so the link survives in the same
    place it appeared in the source — this also happens to fix a pre-existing
    bug where get_text(strip=True) on a tag with nested inline children
    (e.g. <strong>, <a>) stripped whitespace from each fragment individually
    before concatenating, causing adjacent words to silently fuse together
    ("Forurgentcases" instead of "For urgent cases").
  - NEW — page-level `links` field: every <a href> found in main content is
    also recorded as a flat list of {"label", "url", "heading"} dicts, where
    `heading` is whichever section heading the link falls under (same
    breadcrumb tracked by extract_sections()). This lets process_scraped.py's
    organization-card splitter cross-reference which links belong to which
    card without needing fragile character-offset math — it can match a
    card's markdown-link substrings against this list, or just use this list
    directly to build structured per-organization contact fields.
  - NEW — CORE_BLOCKS_ONLY filter: the sitemap contains hundreds of pages
    outside the three per-country blocks (team bios, special-issues essays,
    self-help kits, etc.). For the RAG corpus, only sogi / legal-assistance /
    coi pages are in scope, so the main loop now filters down to those three
    URL prefixes before fetching anything, instead of relying solely on
    EXCLUDE_PATTERNS (which was an exclude-list approach — easy to miss a
    new noise page type; this is an include-list approach, which is safer
    for "only these 3 blocks" since anything new defaults to excluded).
  - NEW — `exists` metadata field: the sitemap's <lastmod> only tells us when
    a URL was last touched in WordPress, not whether the live page actually
    resolves today (pages get unpublished without the sitemap entry being
    removed promptly). This site does NOT use a real HTTP 404 for unpublished
    per-country pages — it returns 200 with a templated placeholder body
    containing the literal text "This page does not exist...yet!" — so HTTP
    status alone can't detect this; `exists` is computed by checking the
    rendered page text for that exact phrase (see PLACEHOLDER_TEXT /
    is_placeholder_page() below) rather than from response.status_code.
"""

import re
import time
import json
import requests
from bs4 import BeautifulSoup
from bs4.element import Tag, NavigableString
from urllib.parse import urlparse

SITEMAP_URL = "https://rightsinexile.org/page-sitemap.xml"
MAX_PAGES = 1000

# Print each page's full parsed JSON to the terminal immediately after
# scraping it, instead of only seeing results after the whole run finishes
# and scraped_data_core.json is written. Useful for catching scraping issues
# (e.g. empty sections, boilerplate leaking through, wrong country/section)
# early instead of waiting through all ~790 pages first.
# Set to False for a quieter one-line-per-page summary instead.
DEBUG_PRINT_JSON = True

# When DEBUG_PRINT_JSON is on, truncate long text fields in the printed
# preview so one page's content doesn't flood several screens of terminal.
# The full untruncated text is still written to scraped_data_core.json regardless
# — this only affects what's printed.
DEBUG_TEXT_PREVIEW_CHARS = 300

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    )
}

# ── NEW: restrict the whole run to the three core per-country blocks ─────────
# Set to False to fall back to the old behavior (scrape everything except
# EXCLUDE_PATTERNS below). True is the new default since the RAG corpus only
# wants sogi / legal-assistance / coi content.
CORE_BLOCKS_ONLY = True

CORE_BLOCK_PREFIXES = (
    "/country-of-origin-information/",
    "/legal-assistance-by-country/",
    "/sexual-orientation-and-gender-identity-country-list/",
)


def is_core_block(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(path.startswith(prefix) for prefix in CORE_BLOCK_PREFIXES)


# ── NEW: page-existence check via placeholder text ────────────────────────────
# This site serves unpublished per-country pages as HTTP 200 with a templated
# "soft 404" body, rather than a real 404 status — the placeholder template
# contains this literal phrase. Matching on rendered text (not status_code)
# is therefore the only reliable way to tell a real page from an empty one.
PLACEHOLDER_TEXT = "This page does not exist...yet!"


def is_placeholder_page(soup: BeautifulSoup) -> bool:
    """
    True if PLACEHOLDER_TEXT appears anywhere in the rendered page text.
    Checked against soup.get_text() (whole document, before any tag
    stripping happens in extract_content) so it still matches regardless of
    which container element the theme happens to wrap the placeholder text
    in on a given page.
    """
    return PLACEHOLDER_TEXT in soup.get_text()


# ── P0 #1: Exclude noise pages ────────────────────────────────────────────────
# Matched against the URL path (case-insensitive). Substring match, not regex,
# kept simple on purpose — add more patterns here as you find them.
# Still applied even when CORE_BLOCKS_ONLY=True, since the 3 core blocks each
# have their own bare hub page (e.g. ".../country-of-origin-information/")
# which isn't a per-country leaf page and shouldn't be scraped as one — but
# none of EXCLUDE_PATTERNS currently matches those hub URLs, so add a pattern
# below if that ever needs excluding too.
EXCLUDE_PATTERNS = [
    "/our-team/",
    "/page-not-found/",
    "-to-be-removed/",
    "/remembering-dr-barbara-harrell-bond-obe/",
]


def is_excluded(url: str) -> bool:
    path = urlparse(url).path.lower()
    return any(pattern in path for pattern in EXCLUDE_PATTERNS)


# ── P0 #2: Section classification ────────────────────────────────────────────
# Order matters: more specific prefixes should be checked before general ones
# where there's any nesting (there isn't currently, but keep it defensive).
SECTION_PREFIXES = [
    ("/country-of-origin-information/", "coi"),
    ("/legal-assistance-by-country/", "legal-assistance"),
    ("/sexual-orientation-and-gender-identity-country-list/", "sogi"),
    ("/special-issues/", "special-issues"),
    ("/self-help-kits/", "self-help-kits"),
    ("/legal-resources/", "legal-resources"),
    ("/interpreter-training/", "interpreter-training"),
    ("/our-team/", "our-team"),  # excluded above, kept here for completeness
]

# The 4 regional human-rights guides sit at root level but are the same
# content type as the nested guides under
# /legal-resources/international-and-regional-human-rights-bodies-and-courts/.
# Tag them manually so they don't fall through as section=None.
MANUAL_SECTION_OVERRIDES = {
    "/guide-to-access-regional-human-rights-africa/": "legal-resources",
    "/guide-to-access-regional-human-rights-the-americas/": "legal-resources",
    "/guide-to-access-regional-human-rights-european-court-of-human-rights/": "legal-resources",
    "/guide-to-access-regional-human-rights-europes-court-of-justice/": "legal-resources",
}


def get_section(url: str) -> str | None:
    path = urlparse(url).path.lower()

    if path in MANUAL_SECTION_OVERRIDES:
        return MANUAL_SECTION_OVERRIDES[path]

    for prefix, section in SECTION_PREFIXES:
        if path.startswith(prefix):
            return section

    return None  # flat/root page — faqs, contact-us, etc.


def get_depth(url: str) -> int:
    path = urlparse(url).path.strip("/")
    if not path:
        return 0
    return len(path.split("/"))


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
    "us minor outlying islands", "wallis and futuna islands", "western sahara", "timor leste",

    # Regional Classifications
    "europe", "european union", "eu", "west africa", "east africa",
    "central africa", "sub-saharan africa", "middle east", "central asia",
    "horn of africa", "great lakes region", "asia pacific", "the americas", "africa", "north america",
]

# Known slug typos / variant spellings -> canonical country name.
# (e.g. the site has both "niue-lgbtqi-resources" and "nieu-lgbtqi-resources")
SLUG_COUNTRY_CORRECTIONS = {
    "nieu": "niue",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    return " ".join(text.split())


def get_text_with_links(tag) -> str:
    """
    Like tag.get_text(strip=True), but converts <a href="URL">label</a>
    into "[label](URL)" markdown syntax instead of silently discarding the
    href. Used for body content (p/ul/ol/li) where preserving contact links
    (Website/Facebook/Email/etc.) matters; NOT used for heading text, where
    a link would be unusual and headings are just short breadcrumb labels.

    Walks the tag's children in document order: NavigableString text is
    emitted as-is, <a> tags with an href become "[label](href)", and any
    other nested tag (e.g. <strong>, <span>) is recursed into so its text
    still comes through even though it carries no link of its own.

    mailto: links are kept as the full "mailto:address" href rather than
    stripped to a bare address, matching how the site's own markdown-style
    rendering looks elsewhere (e.g. "[info@x.com](mailto:info@x.com)").

    Side effect (intentional, and a genuine bug fix on its own): unlike
    tag.get_text(strip=True), which strips whitespace from each text
    fragment individually before concatenating — causing adjacent words on
    either side of a nested inline tag to silently fuse together, e.g.
    "For <strong>urgent</strong> cases" becoming "Forurgentcases" — this
    function concatenates raw fragments first and only collapses
    whitespace once, on the joined result. That preserves the natural word
    spacing that was previously being lost on any body tag with nested
    inline children.
    """
    parts = []
    for child in tag.children:
        if isinstance(child, NavigableString):
            parts.append(str(child))
        elif isinstance(child, Tag):
            if child.name == "a" and child.get("href"):
                label = child.get_text(strip=True)
                href = child["href"].strip()
                if label:
                    parts.append(f"[{label}]({href})")
                else:
                    # Anchor with no visible text (e.g. icon-only link) —
                    # nothing to label it with, so keep the bare URL rather
                    # than emitting an empty "[](url)".
                    parts.append(href)
            else:
                parts.append(get_text_with_links(child))
    raw = "".join(parts)
    return " ".join(raw.split())


def extract_links_from_tag(tag) -> list[dict]:
    """
    Return every {"label", "url"} pair for <a href> tags found anywhere
    inside `tag` (recursive), in document order. Used to build the
    page-level `links` list — a flat record of every link on the page,
    tagged by which section heading it falls under by the caller in
    extract_sections(). This is a separate pass from get_text_with_links()
    (which inlines the same hrefs into the body text as markdown) so that
    process_scraped.py has a clean, structured list to build per-organization
    contact fields from, without needing to re-parse markdown syntax out of
    the chunk text.
    """
    found = []
    for a in tag.find_all("a"):
        href = a.get("href")
        if not href:
            continue
        label = a.get_text(strip=True)
        found.append({"label": label, "url": href.strip()})
    return found


# The <title> tag on this site is "{Page Title} – Rights in Exile" — useful
# as-is for the `title` field, but the site-name suffix shouldn't bleed into
# every fallback-heading section across the whole dataset when used as a
# stand-in for a missing <h1>.
TITLE_SITE_SUFFIX_PATTERN = re.compile(r"\s*[–\-]\s*Rights in Exile\s*$", re.IGNORECASE)


def strip_site_suffix(title: str) -> str:
    return TITLE_SITE_SUFFIX_PATTERN.sub("", title).strip()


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


def slug_country(url: str) -> str | None:
    """
    Derive a single canonical country from the URL slug, e.g.
    '.../syria-coi/' -> 'syria'
    '.../democratic-peoples-republic-of-korea-lgbtqi-resources/' -> 'democratic peoples republic of korea'

    This is more reliable than scanning page content for a *single* country
    value to use as a metadata filter, since slugs are low-noise (one country
    per page in the per-country sections) where page content might mention
    several countries in passing.
    """
    path = urlparse(url).path.strip("/")
    if not path:
        return None
    slug = path.split("/")[-1]
    slug_words = slug.replace("-", " ")

    suffixes = ["coi", "legal assistance", "lgbtqi resources"]
    for suffix in suffixes:
        if slug_words.endswith(suffix):
            slug_words = slug_words[: -len(suffix)].strip()
            break
    else:
        return None  # not a per-country page pattern

    candidate = SLUG_COUNTRY_CORRECTIONS.get(slug_words, slug_words)
    return candidate if candidate in ALL_COUNTRIES else (candidate or None)


# Known auto-generated cross-link blurbs that appear at the end of SOGI and
# legal-assistance pages, pointing to the sister COI/legal-assistance page
# for the same country. These carry no retrieval value on their own and, left
# in place, get merged onto the end of the real content chunk by
# merge_thin_sections() in process_scraped.py — which also corrupts that
# chunk's heading metadata (merge keeps the *last* heading in the chain).
#
# The country name sits in the middle of each phrase and varies per page
# ("Find organisations providing legal assistance to refugees in DRC" vs.
# "...in Syria" vs ...), so these are regex patterns with a wildcard gap
# rather than literal substrings.
BOILERPLATE_PATTERNS = [
    re.compile(r"find organisations providing legal assistance to refugees in .+", re.IGNORECASE),
    re.compile(r"find .+ country of origin information \(coi\) experts", re.IGNORECASE),
    # Cross-link variant seen on legal-assistance pages, pointing to the
    # sister SOGI page for the same country (e.g. Malaysia legal-assistance
    # page linking to "Malaysia LGBTQI+ Resources").
    re.compile(r"find organisations working for refugee lgbtqi\+? rights in .+", re.IGNORECASE),
]


def is_boilerplate(text: str) -> bool:
    return any(pattern.search(text) for pattern in BOILERPLATE_PATTERNS)


# These H3/H4 headings mark cross-link "related pages" widgets pointing to
# the sister COI / legal-assistance / SOGI page for the same country (e.g.
# "Malaysia LGBTQI+ Resources", "Malaysia COI", "Syria Legal Assistance").
# The country name varies, so this is matched as a suffix pattern rather
# than an exact string.
#
# Unlike BOILERPLATE_PATTERNS above (which matches specific known sentences),
# this drops the ENTIRE section by heading, regardless of what text sits
# under it — a cross-link section can contain a sign-off sentence ("we are
# always looking to expand...") that isn't itself a recognized boilerplate
# sentence, but the section as a whole is still just a navigation widget,
# not real content, and shouldn't survive as a chunk.
CROSS_LINK_HEADING_SUFFIXES = [
    "lgbtqi+ resources",
    "lgbtqi resources",
    "coi",
    "legal assistance",
]


def is_cross_link_heading(heading: str | None) -> bool:
    if not heading:
        return False
    lower = heading.strip().lower()
    return any(lower.endswith(suffix) for suffix in CROSS_LINK_HEADING_SUFFIXES)


def extract_sections(main, fallback_heading: str | None = None) -> tuple[list[dict], list[dict]]:
    """
    Walk the page content in document order and group text under its nearest
    preceding heading, preserving up to 3 levels of nesting as a breadcrumb
    path (e.g. "H2 text > H3 text > H4 text").

    Returns (sections, links):
      - sections: list of {"heading": "...", "text": "..."} in document order,
        same as before, except `text` now contains "[label](url)" markdown
        for any links found inside (see get_text_with_links()).
      - links: flat list of {"label", "url", "heading"} for every <a href>
        found in main content, in document order, tagged with whichever
        section heading (same breadcrumb as `sections`) it falls under. This
        is the NEW page-level link record consumed by process_scraped.py's
        organization-card splitter to build structured per-card contact
        fields.

    IMPORTANT: this site's real templates often use H1 only as the page
    title and then jump straight to H4 for actual section headers, skipping
    H2/H3 entirely. The original version of this function only walked
    h1/h2/h3 — H4 tags were invisible to it, so a page following that
    pattern produced exactly one section (heading=None) containing the
    entire page's text with zero internal structure, silently defeating
    heading-based chunking for any page using that template.

    Fix: walk h1 through h6 and track up to 3 nesting levels generically,
    keyed by whichever heading *level* is actually used (not assuming H2 is
    always the top level under H1).

    `fallback_heading` (typically the page's <title> text) is used to label
    any content appearing before the first heading, but ONLY if no real
    <h1> tag is found inside `main` either. Many WordPress/CMS themes render
    the visible page title as a styled <div>/<span>, or as part of a header
    template that sits outside <main>/<article> entirely (and gets stripped
    before this function ever runs) — on pages like that, relying on a
    semantic <h1> alone still leaves the intro section with heading=None.
    Falling back further, to <title>, catches that case too. If a real <h1>
    IS found inside main, it still takes priority over fallback_heading.
    """
    sections = []
    links = []
    current_levels = {}  # depth -> heading text, depth starts at 1
    current_heading = None
    current_body = []
    h1_text = None

    def flush():
        if current_body:
            # Content appearing before the first H2-H6 has no real section
            # heading above it in the DOM (current_heading is still None at
            # that point). Fallback chain: h1_text (a real <h1> found inside
            # main) takes priority; if there isn't one, fall back further to
            # fallback_heading (the page's <title> text, passed in by the
            # caller) — some pages render their visible title as a styled
            # <div>/<span> rather than a semantic <h1>, or via a header
            # template outside main/article that never reaches this
            # function, so relying on <h1> alone still leaves these pages
            # with heading=None. This is a fallback, not a "real" section
            # match: it just means "this text sits directly under the page
            # title, with no narrower heading in between." Tagged via
            # is_fallback so the cross-link filter below doesn't treat the
            # fallback heading as if it were itself a cross-link heading —
            # on this site, page titles and cross-link widget titles share
            # the same "{Country} {Section}" shape, so without this
            # distinction a page's own intro section gets wrongly dropped.
            is_fallback = current_heading is None
            heading = current_heading if not is_fallback else (h1_text or fallback_heading)
            sections.append({
                "heading": heading,
                "text": clean_text(" ".join(current_body)),
                "is_fallback_heading": is_fallback,
            })

    def build_breadcrumb(depth: int) -> str:
        parts = [current_levels[d] for d in sorted(current_levels) if d <= depth]
        return " > ".join(parts)

    for tag in main.find_all(["h1", "h2", "h3", "h4", "h5", "h6", "p", "ul", "ol", "li"]):
        if tag.name == "h1":
            if h1_text is None:  # use the first H1 only, in case of duplicates
                h1_text = tag.get_text(strip=True)
            continue  # page title, not a content section boundary
        if tag.name in ("h2", "h3", "h4", "h5", "h6"):
            flush()
            depth = int(tag.name[1])  # h2 -> 2, h4 -> 4, etc.
            heading_text = tag.get_text(strip=True)

            # Clear any stale deeper levels (e.g. moving from an H4 back to
            # a sibling H2 should drop the previous H3/H4 from the breadcrumb)
            for d in list(current_levels):
                if d >= depth:
                    del current_levels[d]
            current_levels[depth] = heading_text
            current_heading = build_breadcrumb(depth)
            current_body = []
        else:
            # Use get_text_with_links() instead of get_text(strip=True) so
            # <a href> targets survive into the body text as markdown links
            # rather than being silently discarded — see module docstring.
            text = get_text_with_links(tag)
            if text and not is_boilerplate(text):
                current_body.append(text)
                # Record every link in this tag for the page-level `links`
                # list, tagged with the section heading it currently falls
                # under (current_heading is still None for pre-heading
                # intro content — left as None here; the corresponding
                # section's is_fallback_heading/heading resolution happens
                # in flush(), but a None heading is still a usable join key
                # since intro-section links are rare and easy to special-case
                # downstream if needed).
                for link in extract_links_from_tag(tag):
                    links.append({**link, "heading": current_heading})

    flush()
    sections = [s for s in sections if s["text"].strip()]
    # Drop whole sections whose heading marks them as a cross-link "related
    # pages" widget (e.g. "Malaysia COI", "Malaysia LGBTQI+ Resources") —
    # these aren't real content regardless of what text happens to sit
    # under them. Only applied to sections with a real H2-H6 heading match;
    # the H1-fallback intro section is exempt even though the H1 text often
    # has the same shape (e.g. "Malaysia Legal Assistance" also ends in
    # "legal assistance"), since that's the page's own title, not a
    # cross-link to a sister page.
    dropped_headings = {
        s["heading"] for s in sections
        if not s["is_fallback_heading"] and is_cross_link_heading(s["heading"])
    }
    sections = [
        s for s in sections
        if s["is_fallback_heading"] or not is_cross_link_heading(s["heading"])
    ]
    for s in sections:
        del s["is_fallback_heading"]  # internal bookkeeping only, not part of the public shape

    # Drop links that belonged to a cross-link widget section we just
    # removed above — those links point at sister-page navigation, not real
    # organization contact info, and shouldn't appear in the page-level
    # links list either.
    links = [link for link in links if link["heading"] not in dropped_headings]

    return sections, links


def extract_content(url: str, soup: BeautifulSoup, last_modified: str | None, exists: bool = True) -> dict | None:
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    main = soup.find("main") or soup.find("article") or soup.body
    if not main:
        return None

    title = soup.title.string.strip() if soup.title else ""
    # NOTE: must match the tag range walked by extract_sections() below —
    # this site's real templates often use H1 for the page title and jump
    # straight to H4 for actual section headers (H2/H3 skipped entirely).
    # The previous version of this line only looked for h1/h2/h3, so on
    # H4-pattern pages it silently missed every real content heading while
    # still picking up unrelated H3s (e.g. sidebar/cross-link widget titles).
    #
    # H1 is excluded from the cross-link filter (and kept unconditionally),
    # matching extract_sections()'s treatment of H1 as the page title rather
    # than a content section. Without this exclusion, H1 titles on this
    # site's per-country pages — which follow the same "{Country} {Section}"
    # shape as the cross-link widget headings (e.g. "Malaysia Legal
    # Assistance") — get wrongly caught by is_cross_link_heading() too.
    headings = [h.get_text(strip=True) for h in main.find_all("h1")] + [
        h.get_text(strip=True) for h in main.find_all(["h2", "h3", "h4", "h5", "h6"])
        if not is_cross_link_heading(h.get_text(strip=True))
    ]
    # Body text uses get_text_with_links() (not get_text(strip=True)) so
    # link hrefs survive in `content` too, consistent with `sections` —
    # `content` is still used as the scan_text source for extract_countries()
    # below and as the fallback path's raw text, so it should carry the same
    # link-preserving treatment as the structured sections.
    paragraphs = [get_text_with_links(p) for p in main.find_all("p")]
    content = clean_text("\n".join(paragraphs))
    sections, links = extract_sections(main, fallback_heading=strip_site_suffix(title))  # P1 #6 — structural heading->text groups

    # Scan actual page text (title + headings + content), not the URL slug —
    # the URL slug is used separately below for the single canonical `country`
    # field, which is a cleaner signal for per-country pages specifically.
    scan_text = " ".join([title, " ".join(headings), content])

    countries = extract_countries(scan_text)
    country_specific = bool(slug_country(url))
    return {
        "title": title,
        "headings": headings,
        "content": content,               # kept for backward-compat / scan_text use
        "sections": sections,             # P1 #6 — list of {heading, text} in doc order
        "links": links,                   # NEW — flat {label, url, heading} list, page-level
        "countries": countries,           # all countries mentioned in page text
        "country": slug_country(url),     # single canonical country from URL slug, for filtering
        "country_specific": country_specific,
        "section": get_section(url),      # P0 #2 — URL-derived taxonomy section, NOT the same as `sections` above
        "depth": get_depth(url),          # P0 #2
        "last_modified": last_modified,   # P0 #2
        "exists": exists,                 # NEW — False if page body contains PLACEHOLDER_TEXT
    }


def print_debug_preview(data: dict) -> None:
    """
    Print a truncated, readable preview of one scraped page's data to the
    terminal immediately, rather than waiting for the full scrape to finish
    and inspecting scraped_data_core.json afterward. Long text fields are
    truncated for terminal-friendliness; the full data is unaffected since
    this only prints a copy.
    """
    preview = dict(data)  # shallow copy, don't mutate what gets saved

    if preview.get("content"):
        text = preview["content"]
        preview["content"] = (
            text[:DEBUG_TEXT_PREVIEW_CHARS] + "... [truncated]"
            if len(text) > DEBUG_TEXT_PREVIEW_CHARS
            else text
        )

    if preview.get("sections"):
        truncated_sections = []
        for s in preview["sections"]:
            s_copy = dict(s)
            if s_copy.get("text") and len(s_copy["text"]) > DEBUG_TEXT_PREVIEW_CHARS:
                s_copy["text"] = s_copy["text"][:DEBUG_TEXT_PREVIEW_CHARS] + "... [truncated]"
            truncated_sections.append(s_copy)
        preview["sections"] = truncated_sections

    print(json.dumps(preview, indent=2, ensure_ascii=False))


# ── Main scrape loop ──────────────────────────────────────────────────────────

def main():
    print(f"Fetching sitemap from {SITEMAP_URL}...")
    sitemap_response = requests.get(SITEMAP_URL, headers=HEADERS, timeout=10)
    sitemap_soup = BeautifulSoup(sitemap_response.text, "xml")

    # Pull <loc> and <lastmod> together so last_modified survives into metadata.
    url_entries = []
    for url_tag in sitemap_soup.find_all("url"):
        loc_tag = url_tag.find("loc")
        lastmod_tag = url_tag.find("lastmod")
        if loc_tag is None:
            continue
        url_entries.append({
            "url": loc_tag.get_text(strip=True),
            "last_modified": lastmod_tag.get_text(strip=True) if lastmod_tag else None,
        })

    print(f"Found {len(url_entries)} URLs in sitemap.")

    # NEW: restrict to the 3 core per-country blocks first (if enabled), then
    # apply the existing noise-page exclusion on whatever's left. Filtering
    # to core blocks before is_excluded() doesn't change the result here
    # (none of EXCLUDE_PATTERNS currently matches inside the 3 prefixes) but
    # keeps the two filters independent and order-safe if that changes later.
    if CORE_BLOCKS_ONLY:
        before_count = len(url_entries)
        url_entries = [e for e in url_entries if is_core_block(e["url"])]
        print(
            f"CORE_BLOCKS_ONLY=True: kept {len(url_entries)}/{before_count} URLs "
            f"(coi / legal-assistance / sogi only)."
        )

    filtered_entries = [e for e in url_entries if not is_excluded(e["url"])]
    skipped_count = len(url_entries) - len(filtered_entries)
    print(f"Excluded {skipped_count} noise pages. Scraping {len(filtered_entries)} URLs...")

    results = []

    for entry in filtered_entries[:MAX_PAGES]:
        url = entry["url"]
        last_modified = entry["last_modified"]

        try:
            print(f"Scraping: {url}")
            response = requests.get(url, headers=HEADERS, timeout=10)

            # A real HTTP error status still means the page doesn't exist,
            # even though that's not the primary signal this site uses (see
            # below) — handle it the same way as a placeholder match rather
            # than falling through to parse an error page as if it were
            # real content.
            if response.status_code >= 400:
                print(f"  -> HTTP {response.status_code} (exists=False).")
                results.append({
                    "url": url,
                    "title": None,
                    "headings": [],
                    "content": None,
                    "sections": [],
                    "links": [],
                    "countries": [],
                    "country": slug_country(url),
                    "country_specific": bool(slug_country(url)),
                    "section": get_section(url),
                    "depth": get_depth(url),
                    "last_modified": last_modified,
                    "exists": False,
                })
                time.sleep(0.1)
                continue

            if "text/html" not in response.headers.get("Content-Type", ""):
                print("  -> Skipping: Not HTML.")
                continue

            soup = BeautifulSoup(response.text, "html.parser")

            # NEW: this site serves unpublished per-country pages as a real
            # HTTP 200 with a templated "soft 404" body containing the
            # literal text "This page does not exist...yet!" — status code
            # alone can't catch this, so `exists` is driven by scanning the
            # rendered page text for that exact phrase instead.
            page_exists = not is_placeholder_page(soup)

            if not page_exists:
                print("  -> Placeholder page detected (exists=False).")
                results.append({
                    "url": url,
                    "title": None,
                    "headings": [],
                    "content": None,
                    "sections": [],
                    "links": [],
                    "countries": [],
                    "country": slug_country(url),
                    "country_specific": bool(slug_country(url)),
                    "section": get_section(url),
                    "depth": get_depth(url),
                    "last_modified": last_modified,
                    "exists": False,
                })
                time.sleep(0.1)
                continue

            data = extract_content(url, soup, last_modified, exists=page_exists)

            if data:
                data["url"] = url
                results.append(data)
                print(
                    f"  -> OK | section: {data['section']} | depth: {data['depth']} | "
                    f"country: {data['country']} | sections: {len(data['sections'])} | "
                    f"links: {len(data['links'])} | exists: {data['exists']}"
                )
                if DEBUG_PRINT_JSON:
                    print_debug_preview(data)
                    print("-" * 80)

            time.sleep(0.1)

        except requests.RequestException as e:
            # Request-level failures (timeout, connection error, DNS, etc.)
            # also mean the page doesn't currently resolve — record that as
            # exists=False instead of just logging and dropping the URL
            # entirely, so it still shows up in scraped_data_core.json for
            # review rather than silently vanishing.
            print(f"  -> Error scraping {url}: {e} (exists=False)")
            results.append({
                "url": url,
                "title": None,
                "headings": [],
                "content": None,
                "sections": [],
                "links": [],
                "countries": [],
                "country": slug_country(url),
                "country_specific": bool(slug_country(url)),
                "section": get_section(url),
                "depth": get_depth(url),
                "last_modified": last_modified,
                "exists": False,
            })

    with open("scraped_data_core.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    existing_count = sum(1 for r in results if r.get("exists"))
    print(
        f"\nDone. Scraped {len(results)} pages → scraped_data_core.json "
        f"({existing_count} exist, {len(results) - existing_count} do not)"
    )


if __name__ == "__main__":
    main()