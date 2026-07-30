"""
chatbot.py  —  FastAPI RAG chatbot with:
  1. Structured intake phase (user role, origin country, destination
     country, reason for asylum / researcher topic)
  2. Analytics logging of intake choices to intake_log.jsonl
  3. Multi-turn conversational RAG (session history via in-memory store)
  4. Qdrant metadata pre-filtering on countries + sections
  5. Role-aware prompt templates (refugee / legal professional / researcher)
  6. Upfront delivery of destination-country legal-assistance/SOGI links and
     origin-country COI links at the start of the RAG phase

Session flow
────────────
  POST /session/start          → returns session_id, sends first intake question
  POST /session/intake         → advance through intake questions; returns next
                                  question or {"phase": "rag", ...} when done
  POST /session/message        → multi-turn RAG; requires session_id + message
  GET  /analytics/summary      → aggregated counts of intake choices

Intake steps
────────────
  1. user_role            — refugee / legal_professional / researcher
  2. origin_country        — picker (VALID_COUNTRIES); the country the
                              person is from / fleeing
  3. destination_country    — picker (VALID_COUNTRIES); the country the
                              person is in or applying for asylum in
  4a. reason (refugee/legal_professional) — multi-select buttons mapping
      deterministically to sections (political/war -> legal-assistance,
      LGBTQI+ -> sogi, statelessness/detention/etc. -> special-issues),
      plus a free-text "other" option: rewritten by the LLM into a
      keyword-rich search query (rewrite_other_reason()) and seeded into
      session history, rather than classified into a fixed section — the
      first RAG-phase turn's own rewrite_query() call picks it up from
      history and classifies sections/countries from it naturally
  4b. research_topic (researcher) — free-text "what would you like to
      research", classified by the LLM into VALID_SECTIONS (countries are
      already fixed from steps 2-3, not re-extracted here)

  Researcher role is special-cased at steps 2-3: rather than the
  origin/destination pair (which presumes the user is fleeing or applying
  for asylum somewhere), researchers are asked a single, neutrally-framed
  "which country are you interested in researching?" question
  (RESEARCHER_COUNTRY_STEP), occupying step index 1 only — step index 2 is
  skipped entirely for this role (see get_step()/session_intake()).

  On completing intake, the transition into the RAG phase includes an
  upfront message with relevant links:
    - refugee / legal_professional: destination country's legal-assistance
      (or SOGI, if LGBTQI+ was selected) links, plus origin country's COI
      links.
    - researcher: the single researched country's COI links plus its
      legal-assistance links (same two link categories, just both keyed to
      the one country instead of split across origin/destination).
  Each link category is listed if found, or explicitly noted as
  unavailable if not.

Per-message country/section classification (RAG phase)
────────────────────────────────────────────────────────
  get_turn_query() decides whether rewrite_query()'s LLM call is needed for
  this turn. It is skipped only on the very first RAG-phase turn of a
  refugee/legal_professional session whose reason was fully deterministic
  (no "other" free text) — session["history"] is still empty at that point
  and REASON_OPTIONS already gave the session correct sections, so the raw
  message is used verbatim as the search query with no LLM call. Every
  other turn (any follow-up message, or any session where "other" seeded a
  synthetic history entry during intake, or a researcher session) goes
  through rewrite_query().

  rewrite_query() is a single LLM call that looks at BOTH the recent
  conversation history AND the current message, and returns:
    - a short, keyword-rich BM25 search query that reflects the merged
      context (not just the current message in isolation) — e.g. if the
      user said "what about Germany?" right after asking about legal aid,
      the keyword query should carry "legal aid Germany", not just
      "Germany"
    - sections relevant to the CURRENT turn
    - countries relevant to the CURRENT turn

  Turn-level sections/countries from that call are then UNIONED with the
  session-level countries/sections already established during intake (or
  accumulated from earlier turns) — never replaced. This means intake's
  origin/destination countries (or the researcher's single country) and
  initial reason-derived sections are never silently dropped just because
  a later message doesn't repeat them, while still letting the
  conversation expand the filter as new countries/topics come up. The
  union is persisted back into session["countries"] / session["sections"]
  after every turn, so the context accumulates permanently for the rest of
  the conversation.

Existence-aware grounding (no-hallucination guard)
────────────────────────────────────────────────────────
  process_scraped.py now forwards scrape.py's page-level `exists` field
  into every chunk's metadata (defaulting True for older data without the
  field). In practice an exists=False page already produces zero chunks
  upstream (process_scraped.py's content=None fallback returns [] before
  any Document is built), so no exists=False chunk should ever actually
  reach chunks.pkl/Qdrant — but this module treats that as a property to
  defend, not assume:
    - _bm25_eligible_chunks() and build_retriever()'s Qdrant filter both
      exclude any chunk with exists=False, so a chunk that somehow slipped
      through upstream is never offered to either retriever.
    - More importantly, when a query mentions a specific country and that
      country has literally zero chunks for the relevant section(s) in
      all_chunks (not just zero matches for this particular search query),
      that is a confirmed-absence fact distinct from "retrieval just
      didn't find anything." has_any_chunks_for() checks this directly
      against the full chunk set, independent of BM25/Qdrant scoring, and
      the result is injected into the answer prompt as an explicit
      "CONFIRMED NO RESOURCES EXIST for: {country} ({section})" line per
      country in scope, so the LLM is told the absence as ground truth
      rather than left to infer it (or worse, fill the gap from outside
      knowledge) from an empty-looking context block.
"""

import asyncio
import difflib
import json
import os
import pickle
import uuid
import time
import sys
import httpx
import tiktoken
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from langchain_core.retrievers import BaseRetriever
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from langchain_community.cross_encoders import HuggingFaceCrossEncoder
from langchain_classic.retrievers import EnsembleRetriever, ContextualCompressionRetriever
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter


# ── Analytics log ─────────────────────────────────────────────────────────────

ANALYTICS_LOG = Path("intake_log.jsonl")


def log_intake(
    session_id: str,
    user_role: str | None,
    countries: list[str],
    sections: list[str],
) -> None:
    """Append one JSON line per completed intake to intake_log.jsonl."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "user_role": user_role,
        "countries": countries,
        "sections": sections,
    }
    with ANALYTICS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


# ── Country taxonomy ──────────────────────────────────────────────────────────

VALID_COUNTRIES: list[str] = [
    "afghanistan", "africa", "albania", "algeria", "american samoa", "andorra",
    "angola", "anguilla", "antigua and barbuda", "argentina", "armenia", "aruba",
    "asia pacific", "australia", "austria", "azerbaijan", "bahamas", "bahrain",
    "bangladesh", "barbados", "belarus", "belgium", "belize", "benin", "bermuda",
    "bhutan", "bolivia", "bosnia and herzegovina", "bosnia herzegovina", "botswana",
    "brazil", "british virgin islands", "brunei", "brunei darussalam", "bulgaria",
    "burkina faso", "burundi", "cambodia", "cameroon", "canada", "cape verde",
    "cayman islands", "central african republic", "chad", "channel islands", "chile",
    "china", "colombia", "comoros", "congo", "cook islands", "costa rica",
    "cote divoire", "croatia", "cuba", "cyprus", "czech republic", "czechia",
    "democratic peoples republic of korea", "democratic republic of the congo",
    "denmark", "djibouti", "dominica", "dominican republic", "ecuador", "egypt",
    "el salvador", "equatorial guinea", "eritrea", "estonia", "eswatini", "ethiopia",
    "europe", "faeroe islands", "faroe islands", "fiji", "finland", "france",
    "french guiana", "french polynesia", "gabon", "gambia", "georgia", "germany",
    "ghana", "gibraltar", "greece", "greenland", "grenada", "guadeloupe", "guam",
    "guatemala", "guinea", "guyana", "haiti", "holy see", "honduras", "hong kong",
    "hong kong sar", "hungary", "iceland", "india", "indonesia", "iran", "iraq",
    "ireland", "isle of man", "israel", "italy", "jamaica", "japan", "jordan",
    "kazakhstan", "kenya", "kiribati", "kuwait", "kyrgyzstan",
    "lao peoples democratic republic", "latvia", "lebanon", "lesotho", "liberia",
    "libya", "liechtenstein", "lithuania", "luxembourg", "macao", "macao china",
    "madagascar", "malawi", "malaysia", "maldives", "mali", "malta",
    "marshall islands", "martinique", "mauritania", "mauritius", "mexico",
    "micronesia", "moldova", "monaco", "mongolia", "montenegro", "montserrat",
    "morocco", "mozambique", "myanmar", "namibia", "nauru", "nepal", "netherlands",
    "netherlands antilles", "new caledonia", "new zealand", "nicaragua", "nieu",
    "niger", "nigeria", "niue", "norfolk island", "north america", "north macedonia",
    "northern mariana islands", "norway", "oman", "pakistan", "palau", "palestine",
    "panama", "papua new guinea", "paraguay", "peru", "philippines", "pitcairn",
    "poland", "portugal", "puerto rico", "qatar", "republic of moldova",
    "republic of south sudan", "reunion", "romania", "russian federation", "rwanda",
    "saint helena", "saint kitts and nevis", "saint lucia",
    "saint pierre and miquelon", "saint vincent and grenadines",
    "saint vincent and the grenadines", "samoa", "san marino", "sao tome and principe",
    "saudi arabia", "senegal", "serbia", "seychelles", "sierra leone", "singapore",
    "slovakia", "slovenia", "solomon islands", "somalia", "south africa",
    "south korea", "south sudan", "spain", "sri lanka", "sudan", "suriname",
    "sweden", "switzerland", "syria", "taiwan", "tajikistan", "tanzania", "thailand",
    "the americas", "timor leste", "togo", "tokelau", "tonga", "trinidad and tobago",
    "tunisia", "turkiye", "turkmenistan", "turks and caicos islands", "tuvalu",
    "uganda", "uk", "ukraine", "united arab emirates", "united kingdom",
    "united states", "united states virgin islands", "uruguay", "us",
    "us minor outlying islands", "uzbekistan", "vanuatu", "venezuela", "vietnam",
    "wallis and futuna islands", "western sahara", "yemen", "zambia", "zimbabwe",
]

# Common colloquial/alternate names that real users type, mapped to the
# formal/diplomatic VALID_COUNTRIES form. Checked before exact-match
# validation in normalize_country() — without this, a perfectly clear
# answer like "Russia" gets silently discarded because the canonical entry
# is "russian federation", not "russia". Necessarily incomplete; extend as
# more gaps are found.
COUNTRY_ALIASES: dict[str, str] = {
    "russia": "russian federation",
    "north korea": "democratic peoples republic of korea",
    "dprk": "democratic peoples republic of korea",
    "laos": "lao peoples democratic republic",
    "ivory coast": "cote divoire",
    "côte d'ivoire": "cote divoire",
    "cote d'ivoire": "cote divoire",
    "drc": "democratic republic of the congo",
    "dr congo": "democratic republic of the congo",
    "congo-kinshasa": "democratic republic of the congo",
    "congo-brazzaville": "congo",
    "usa": "united states",
    "u.s.a.": "united states",
    "u.s.": "us",
    "america": "united states",
    "uae": "united arab emirates",
    "burma": "myanmar",
    "swaziland": "eswatini",
    "macedonia": "north macedonia",
    "cape verde islands": "cape verde",
    "vatican": "holy see",
    "vatican city": "holy see",
    "bosnia": "bosnia and herzegovina",
    "moldova": "republic of moldova",
    "south sudan republic": "republic of south sudan",
    "hong kong china": "hong kong",
    "macau": "macao",
    "england": "united kingdom",
    "britain": "united kingdom",
    "great britain": "united kingdom",
}

_FUZZY_MATCH_CUTOFF = 0.8

# Fuzzy-match candidate pool includes BOTH canonical VALID_COUNTRIES
# entries AND COUNTRY_ALIASES keys — a misspelling like "rusia" is a much
# closer edit-distance match to the alias key "russia" than to the formal
# canonical entry "russian federation". Without alias keys in the pool,
# fuzzy matching would either miss the match or drift toward an unrelated
# country sharing more letters with the formal name.
_FUZZY_CANDIDATES: dict[str, str] = {c: c for c in VALID_COUNTRIES}
_FUZZY_CANDIDATES.update(COUNTRY_ALIASES)


def normalize_country(name: str) -> str | None:
    """
    Resolve a country string (as typed by a user, picked from a dropdown,
    or returned by the LLM) to its canonical VALID_COUNTRIES form. Tries,
    in order: COUNTRY_ALIASES exact match, VALID_COUNTRIES exact match,
    then a conservative fuzzy match (cutoff=0.8, single best match) to
    catch misspellings without risking a wrong-country false positive
    (e.g. cutoff=0.8 was chosen specifically because looser cutoffs like
    0.6 cause "rusia" to incorrectly match "syria").

    Returns None if nothing resolves with reasonable confidence.
    """
    if not name:
        return None
    lower = name.strip().lower()
    if lower in COUNTRY_ALIASES:
        return COUNTRY_ALIASES[lower]
    if lower in VALID_COUNTRIES:
        return lower
    close = difflib.get_close_matches(lower, _FUZZY_CANDIDATES.keys(), n=1, cutoff=_FUZZY_MATCH_CUTOFF)
    if close:
        return _FUZZY_CANDIDATES[close[0]]
    return None


# A handful of VALID_COUNTRIES entries need a specific display form that
# plain str.title() gets wrong or that just reads better written out
# properly. Anything not listed falls through to .title(), correct for the
# large majority of entries (e.g. "germany" -> "Germany").
_COUNTRY_DISPLAY_OVERRIDES: dict[str, str] = {
    "russian federation": "Russian Federation",
    "democratic peoples republic of korea": "Democratic People's Republic of Korea (North Korea)",
    "lao peoples democratic republic": "Lao People's Democratic Republic (Laos)",
    "cote divoire": "Côte d'Ivoire (Ivory Coast)",
    "us": "US",
    "uk": "UK",
    "uae": "UAE",
    "usa": "USA",
    "us minor outlying islands": "US Minor Outlying Islands",
    "united states virgin islands": "United States Virgin Islands",
    "saint vincent and grenadines": "Saint Vincent and the Grenadines",
    "macao china": "Macao, China",
    "hong kong sar": "Hong Kong SAR",
    "holy see": "Holy See (Vatican City)",
    "the americas": "The Americas",
}


def country_display_label(value: str) -> str:
    """
    Render a canonical VALID_COUNTRIES value as a human-readable label for
    display in a picker UI, e.g. "russian federation" -> "Russian
    Federation". Falls back to str.title() for entries not explicitly
    listed in _COUNTRY_DISPLAY_OVERRIDES.
    """
    return _COUNTRY_DISPLAY_OVERRIDES.get(value, value.title())


# ── Section taxonomy ──────────────────────────────────────────────────────────
# Confirmed against the actual chunks.pkl metadata produced by
# process_scraped.py (single string field per chunk, hyphenated, lowercase).
# Chunks with no section (e.g. the homepage) have section=None and are
# naturally excluded by any section filter (since Qdrant match conditions
# never match a null field).

VALID_SECTIONS: list[str] = [
    "coi",
    "legal-assistance",
    "sogi",
    "special-issues",
    "self-help-kits",
    "legal-resources",
    "interpreter-training",
]

# Concrete description of what each section actually contains, used to
# build a richer classifier prompt than a bare list of section names —
# without this, the model has nothing to disambiguate against and will
# visibly over-match sections like "sogi" even for messages with zero
# LGBTQ-related content. Grounded in what scrape.py's SECTION_PREFIXES
# actually maps each URL path to, not guessed.
SECTION_DESCRIPTIONS: dict[str, str] = {
    "coi": (
        "Country of origin information — conditions, human rights "
        "situation, and risks in a person's home/origin country. Use this "
        "for questions about what's happening IN a specific country (e.g. "
        "persecution risks, general conditions), not about applying for "
        "asylum somewhere else."
    ),
    "legal-assistance": (
        "Directories of legal aid organisations and lawyers, by country. "
        "Use this for ANY question about the asylum application process, "
        "procedures, deadlines, how/where to apply, or finding legal help "
        "— this is the default/most common match for general asylum "
        "questions, even if the message doesn't explicitly say 'lawyer' "
        "or 'legal aid'."
    ),
    "sogi": (
        "Sexual orientation and gender identity — resources specifically "
        "for LGBTQI+ asylum seekers and refugees. Use this ONLY when the "
        "message explicitly concerns sexual orientation, gender identity, "
        "or LGBTQI+-specific persecution/support. Do NOT use this just "
        "because the message mentions asylum in general — most asylum "
        "questions are NOT about SOGI."
    ),
    "special-issues": (
        "Cross-cutting topics like statelessness, detention, family "
        "reunification, unaccompanied minors, mental health, healthcare, "
        "work and education. Use this for a specific named issue from "
        "this list, not for general asylum-process questions."
    ),
    "self-help-kits": (
        "Practical how-to guides and toolkits for self-representing "
        "asylum seekers (e.g. how to prepare your own case)."
    ),
    "legal-resources": (
        "General legal reference material not tied to a single country: "
        "regional/international human rights bodies, courts, and guides "
        "to broader legal frameworks/conventions. Use this for questions "
        "about international or regional legal instruments and "
        "institutions THEMSELVES (e.g. 'what is the Refugee Convention', "
        "'how does the European Court of Human Rights work'), NOT for "
        "'what is the legal framework for asylum in {country}' — that "
        "phrasing is really asking about country X's asylum PROCESS, "
        "which belongs in legal-assistance (and coi, if the question also "
        "touches on conditions in that country)."
    ),
    "interpreter-training": (
        "Training and resources for interpreters/translators working "
        "with refugees and asylum seekers."
    ),
}

_SECTION_DESCRIPTIONS_BLOCK = "\n".join(
    f"  - {s}: {SECTION_DESCRIPTIONS[s]}" for s in VALID_SECTIONS
)
_COUNTRIES_BLOCK = "\n".join(f"  - {c}" for c in VALID_COUNTRIES)


# ── Reason-for-asylum taxonomy (intake step 4a) ───────────────────────────────
# Deterministic, non-LLM mapping from a reason button to a section. Most
# reasons map straight to legal-assistance (the asylum-process/legal-aid
# directory for the destination country) since "why" someone is seeking
# asylum doesn't usually change WHICH section of the site is relevant —
# legal-assistance covers the general application process regardless of
# the underlying reason. LGBTQI+ is the one reason that maps to a
# genuinely different section (sogi) because the site has dedicated
# LGBTQI+ resources distinct from general legal aid. The special-issues
# reasons map to the single generic "special-issues" section (chunks.pkl
# doesn't have separate per-issue sections — see design discussion).
#
# "other" IS listed here, but maps to None rather than a section: a
# free-text "other" reason isn't a fixed section match, it's handled via
# rewrite_other_reason() instead — a single LLM call that rewrites the
# person's free text into a keyword-rich search query, which gets seeded
# into session history so it shapes the first /session/message turn's
# own query/section classification (see the reason_multi_choice handling
# in session_intake()). The None entry here is documentation only — the
# runtime code special-cases "other" before ever consulting this dict.
REASON_OPTIONS: dict[str, str | None] = {
    "political": "legal-assistance",
    "war": "legal-assistance",
    "lgbtqi": "sogi",
    "statelessness": "special-issues",
    "detention": "special-issues",
    "family_reunification": "special-issues",
    "unaccompanied_minors": "special-issues",
    "mental_health": "special-issues",
    "healthcare": "special-issues",
    "work_and_education": "special-issues",
    "other": None,
}

REASON_BUTTON_LABELS: dict[str, str] = {
    "political": "Political persecution",
    "war": "War or armed conflict",
    "lgbtqi": "LGBTQI+ persecution",
    "statelessness": "Statelessness",
    "detention": "Detention",
    "family_reunification": "Family reunification",
    "unaccompanied_minors": "Unaccompanied minor",
    "mental_health": "Mental health support",
    "healthcare": "Healthcare access",
    "work_and_education": "Work and education",
    "other": "Other (please describe)",
}


# ── Intake question tree ──────────────────────────────────────────────────────
# Steps 2-3 (origin_country, destination_country) are rendered as a picker
# by the frontend: country_options/country_labels are attached to the
# IntakeResponse for these steps (see session_intake), same shape used
# elsewhere for the no-country-found fallback picker.
#
# Step 4 branches at runtime based on user_role (see session_intake):
# refugee/legal_professional get the "reason" multi-select step;
# researcher gets "research_topic" free text instead. Both are still
# modeled as a single INTAKE_STEPS entry each since intake_step is a flat
# index — the branch is a presentation/handling difference, not a
# structural one, keeping this list's indexing simple.
#
# Researchers also branch at step index 1: get_step() substitutes
# RESEARCHER_COUNTRY_STEP (a single neutral country picker) in place of
# origin_country, and session_intake() skips step index 2
# (destination_country) entirely for this role — see get_step() and the
# "country_picker" handling in session_intake() for details. This is
# because origin/destination framing ("country you're fleeing" / "country
# you're applying for asylum in") doesn't apply to someone who isn't
# seeking asylum themselves.

INTAKE_STEPS = [
    {
        "id": "user_role",
        "question": (
            "Welcome to the Rights in Exile Assistant.\n\n"
            "To help me give you the most useful information, could you tell me "
            "who you are?"
        ),
        "type": "single_choice",
        "options": {
            "refugee": "refugee",
            "legal_professional": "legal_professional",
            "researcher": "researcher",
        },
        "button_labels": {
            "refugee": "I am a refugee, asylum seeker, or displaced person",
            "legal_professional": "I am a lawyer, legal professional, or caseworker",
            "researcher": "I am a researcher, student, or just interested in the topic",
        },
        "field": "user_role",
    },
    {
        "id": "origin_country",
        "question": (
            "Which country are you originally from, or fleeing from? "
            "Please pick from the list."
        ),
        "type": "country_picker",
        "field": "origin_country",
    },
    {
        "id": "destination_country",
        "question": (
            "Which country are you currently in, or applying for asylum in? "
            "Please pick from the list."
        ),
        "type": "country_picker",
        "field": "destination_country",
    },
    {
        "id": "reason",
        "question": (
            "What is the main reason you are seeking asylum? You can select "
            "more than one option that applies, or describe it in your own "
            "words under 'Other'."
        ),
        "type": "reason_multi_choice",
        "options": REASON_OPTIONS,
        "button_labels": REASON_BUTTON_LABELS,
        "field": "reasons",
    },
]

# Replaces the "origin_country" step above (step index 1) when
# user_role == "researcher". Single, neutrally-framed country question —
# no origin/destination split, since a researcher isn't fleeing or
# applying for asylum anywhere themselves. Stored in the "destination_country"
# field for researchers (see session_intake() country_picker handling and
# the RAG-phase transition logic) so the rest of the pipeline (which reads
# countries primarily off origin/destination) needs no separate code path
# downstream — it's simply treated as the researcher's one country of
# interest.
RESEARCHER_COUNTRY_STEP = {
    "id": "research_country",
    "question": (
        "Which country are you interested in researching? "
        "Please pick from the list."
    ),
    "type": "country_picker",
    "field": "destination_country",
}

# Replaces the "reason" step above when user_role == "researcher" — same
# position in the flow (step index 3), different question type/handling.
# Purely a free-text prompt for the researcher to describe their topic in
# their own words; no buttons or picker.
RESEARCHER_STEP = {
    "id": "research_topic",
    "question": (
        "What would you like to research? Please describe the specific "
        "topic, legal question, or area you're investigating."
    ),
    "type": "free_text",
    "field": "research_topic",
}


def get_step(session: dict, step_index: int) -> dict:
    """
    Return the INTAKE_STEPS entry for step_index, with two researcher-only
    substitutions (session's user_role must already be set, which is
    always true by the time this matters since user_role is collected at
    step_index 0, before either branch below is ever reached):

      - step_index 1 ("origin_country") -> RESEARCHER_COUNTRY_STEP, a
        single neutral "which country are you researching?" question.
      - step_index 3 ("reason") -> RESEARCHER_STEP, the free-text
        research_topic prompt.

    step_index 2 ("destination_country") is NOT substituted here — for
    researchers it's skipped entirely by session_intake() advancing past
    it, since RESEARCHER_COUNTRY_STEP already covers their one country in
    a single question. See session_intake()'s country_picker handling.
    """
    if session.get("user_role") == "researcher":
        if step_index == 1:
            return RESEARCHER_COUNTRY_STEP
        if step_index == 3:
            return RESEARCHER_STEP
    return INTAKE_STEPS[step_index]


# ── In-memory session store ───────────────────────────────────────────────────

SESSIONS: dict[str, dict[str, Any]] = {}
SESSION_TTL = 3600
SESSION_TIMESTAMPS: dict[str, float] = {}


def new_session() -> tuple[str, dict]:
    sid = str(uuid.uuid4())
    session = {
        "phase": "intake",
        "intake_step": 0,
        "user_role": None,
        "origin_country": None,
        "destination_country": None,
        "reasons": [],
        "research_topic": None,
        "countries": [],
        "sections": [],
        "history": [],
    }
    SESSIONS[sid] = session
    SESSION_TIMESTAMPS[sid] = time.time()
    return sid, session


def get_session(sid: str) -> dict:
    if sid not in SESSIONS:
        raise HTTPException(status_code=404, detail="Session not found. Call /session/start first.")
    SESSION_TIMESTAMPS[sid] = time.time()
    return SESSIONS[sid]


def evict_stale_sessions() -> None:
    now = time.time()
    stale = [k for k, ts in SESSION_TIMESTAMPS.items() if now - ts > SESSION_TTL]
    for k in stale:
        SESSIONS.pop(k, None)
        SESSION_TIMESTAMPS.pop(k, None)


# ── Retriever setup (runs once at startup) ────────────────────────────────────

print("Loading embedding model...")
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)

print("Connecting to Qdrant DB...")
qdrant_client = None
vector_db = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global qdrant_client, vector_db
    qdrant_client = QdrantClient(path="./qdrant_db")
    vector_db = QdrantVectorStore(
        client=qdrant_client,
        collection_name="rag_collection",
        embedding=embedding_model,
    )
    yield
    qdrant_client.close()


print("Loading BM25 chunks...")
CHUNKS_PATH = Path(__file__).resolve().parent.parent / "process_scraped" / "chunks.pkl"
with open(CHUNKS_PATH, "rb") as f:
    all_chunks = pickle.load(f)

print("Loading reranker model...")
reranker_model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
reranker = CrossEncoderReranker(model=reranker_model, top_n=4)


# ── Infomaniak / Apertus API client ───────────────────────────────────────────

_INFOMANIAK_API_KEY = os.environ.get("INFOMANIAK_API_KEY")
_INFOMANIAK_PRODUCT_ID = os.environ.get("INFOMANIAK_PRODUCT_ID")

if not _INFOMANIAK_API_KEY:
    sys.exit("ERROR: INFOMANIAK_API_KEY environment variable is not set.")
if not _INFOMANIAK_PRODUCT_ID:
    sys.exit("ERROR: INFOMANIAK_PRODUCT_ID environment variable is not set.")

INFOMANIAK_MODEL    = "swiss-ai/Apertus-70B-Instruct-2509"
INFOMANIAK_BASE_URL = f"https://api.infomaniak.com/2/ai/{_INFOMANIAK_PRODUCT_ID}/openai/v1"

_INFOMANIAK_HEADERS = {
    "Authorization": f"Bearer {_INFOMANIAK_API_KEY}",
    "Content-Type":  "application/json",
}


def count_tokens_estimate(text: str) -> int:
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def call_infomaniak(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
) -> str:
    full_prompt = f"{system_prompt}\n\n{user_prompt}" if system_prompt else user_prompt
    estimated = count_tokens_estimate(full_prompt)
    print(f"[Token Preview] ~{estimated} tokens (tiktoken) → {INFOMANIAK_MODEL}")

    payload = {
        "model": INFOMANIAK_MODEL,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }

    response = httpx.post(
        f"{INFOMANIAK_BASE_URL}/chat/completions",
        headers=_INFOMANIAK_HEADERS,
        json=payload,
        timeout=60.0,
    )
    response.raise_for_status()
    data = response.json()

    answer        = data["choices"][0]["message"]["content"]
    input_tokens  = data["usage"]["prompt_tokens"]
    output_tokens = data["usage"]["completion_tokens"]
    print(f"[Tokens] input={input_tokens} | output={output_tokens} | total={input_tokens + output_tokens}")

    return answer


# ── Retriever builder ─────────────────────────────────────────────────────────

def _bm25_eligible_chunks(countries: list[str], sections: list[str]) -> list:
    """
    Filter all_chunks down to the subset BM25 should rank over, mirroring
    Qdrant's metadata filter so BM25 doesn't surface chunks from countries
    or sections the user explicitly isn't asking about.

    Rules:
      - A chunk is excluded outright if its metadata says exists=False.
        In practice this should never trigger (process_scraped.py already
        produces zero chunks for exists=False pages), but BM25 should
        never be able to rank/surface such a chunk if one ever exists.
      - Country: a chunk passes if its country is in the requested list
        OR its country is None/untagged (generic, non-country-specific
        pages stay searchable regardless of which countries are in
        scope). It's excluded only if it's tagged with a SPECIFIC country
        that does not match any requested country — i.e. once a country
        is named in the query, every other country's pages are filtered
        out, but untagged/general pages are not penalized for lacking a
        country tag at all.
      - Section: same rule, mirrored for sections.

    If no countries/sections were requested, no filtering happens on that
    axis at all.
    """
    countries_lower = {c.lower() for c in countries}
    eligible = []
    for doc in all_chunks:
        if doc.metadata.get("exists", True) is False:
            continue

        chunk_country = doc.metadata.get("country")
        if countries_lower and chunk_country is not None and chunk_country.lower() not in countries_lower:
            continue

        chunk_section = doc.metadata.get("section")
        if sections and chunk_section is not None and chunk_section not in sections:
            continue

        eligible.append(doc)
    return eligible


def _filter_country_mismatch(docs: list, countries: list[str]) -> list:
    """
    Drop any doc whose country metadata is a SPECIFIC country that is not
    among `countries`. Mirrors the country rule in _bm25_eligible_chunks()
    (untagged/None-country docs are always kept — see that docstring for
    why), but applied to an already-retrieved result list rather than to
    the candidate pool before retrieval.

    This exists as an explicit, separate enforcement point rather than
    relying solely on _bm25_eligible_chunks() having pre-filtered BM25's
    index: BM25Retriever is a lexical ranker with no awareness of the
    country filter once it's been constructed, so this is what actually
    guarantees a mismatched-country URL can never appear in BM25's
    returned results — not just "shouldn't have been in the index it
    searched," but "is not present in what came back," checked directly
    against each doc's own metadata at the point of use.

    If `countries` is empty, no filtering happens (nothing was asked for,
    so nothing is excluded on this axis).
    """
    if not countries:
        return docs
    countries_lower = {c.lower() for c in countries}
    filtered = []
    for doc in docs:
        chunk_country = doc.metadata.get("country")
        if chunk_country is not None and chunk_country.lower() not in countries_lower:
            continue
        filtered.append(doc)
    return filtered


class _CountryFilteredBM25(BaseRetriever):
    """
    BaseRetriever subclass wrapping a BM25Retriever, applying
    _filter_country_mismatch() to every result it returns.

    Must be a real BaseRetriever subclass (not a plain duck-typed wrapper)
    because EnsembleRetriever is a Pydantic model whose `retrievers` field
    is typed `list[Runnable[...]]` and validates each entry with
    `isinstance` — a plain class with a matching `.invoke()` method fails
    that validation outright, even though it behaves identically at
    runtime. Subclassing BaseRetriever (itself a Runnable) is what makes
    this wrapper acceptable to the ensemble.

    Wrapping at this level (rather than only filtering in
    retrieve_with_url_trace()) guarantees the filter is enforced wherever
    this retriever is invoked from — the ensemble calls
    bm25_retriever.invoke() internally during ensemble.invoke(), so
    filtering only at the trace call site would leave that internal call
    unfiltered and let a mismatched-country URL flow through to the
    answer even if the trace log looked clean.
    """

    bm25: Any
    countries: list[str] = []

    model_config = ConfigDict(arbitrary_types_allowed=True)

    def _get_relevant_documents(self, query: str, *, run_manager=None) -> list:
        docs = self.bm25.invoke(query)
        return _filter_country_mismatch(docs, self.countries)

    async def _aget_relevant_documents(self, query: str, *, run_manager=None) -> list:
        docs = await self.bm25.ainvoke(query)
        return _filter_country_mismatch(docs, self.countries)


def has_any_chunks_for(country: str, sections: list[str]) -> bool:
    """
    True if all_chunks contains at least one chunk tagged with this exact
    country AND any of the given sections (or any section at all, if
    sections is empty). This is a direct, full-corpus existence check —
    independent of any particular search query, BM25 score, or Qdrant
    similarity — used to distinguish "this country/section combination
    has zero indexed resources at all" from "retrieval didn't surface
    anything for this specific phrasing." Excludes exists=False chunks
    (defensive; see _bm25_eligible_chunks docstring — these shouldn't
    exist in all_chunks regardless).
    """
    country_lower = country.lower()
    for doc in all_chunks:
        if doc.metadata.get("exists", True) is False:
            continue
        if doc.metadata.get("country") != country_lower:
            continue
        if sections and doc.metadata.get("section") not in sections:
            continue
        return True
    return False


def build_retriever(countries: list[str], sections: list[str]) -> ContextualCompressionRetriever:
    must_conditions = []

    if countries:
        country_conditions = [
            {"key": "metadata.country", "match": {"value": c.lower()}}
            for c in countries
        ]
        must_conditions.append({"should": country_conditions})

    if sections:
        section_conditions = [
            {"key": "metadata.section", "match": {"value": s}}
            for s in sections
        ]
        if section_conditions:
            must_conditions.append({"should": section_conditions})

    # Exclude exists=False chunks from Qdrant retrieval outright. Mirrors
    # the same exclusion in _bm25_eligible_chunks() — belt-and-suspenders,
    # since these chunks shouldn't exist in the collection at all, but if
    # one ever does (e.g. a future scrape.py regression), neither
    # retriever should be able to surface it.
    must_not_conditions = [
        {"key": "metadata.exists", "match": {"value": False}},
    ]

    search_kwargs: dict[str, Any] = {"k": 8}
    search_kwargs["filter"] = Filter(must=must_conditions, must_not=must_not_conditions)

    dense = vector_db.as_retriever(search_kwargs=search_kwargs)

    bm25_chunks = _bm25_eligible_chunks(countries, sections)
    bm25_raw = BM25Retriever.from_documents(bm25_chunks)
    bm25_raw.k = 8
    bm25 = _CountryFilteredBM25(bm25=bm25_raw, countries=countries)

    ensemble = EnsembleRetriever(
        retrievers=[bm25, dense],
        weights=[0.4, 0.6],
    )

    return ContextualCompressionRetriever(
        base_compressor=reranker,
        base_retriever=ensemble,
    )


def retrieve_with_url_trace(
    retriever: ContextualCompressionRetriever,
    query: str,
) -> tuple[list, list[str], list[str]]:
    ensemble: EnsembleRetriever = retriever.base_retriever
    bm25_retriever = ensemble.retrievers[0]
    dense_retriever = ensemble.retrievers[1]

    # Call each retriever separately
    bm25_docs = bm25_retriever.invoke(query)
    dense_docs = dense_retriever.invoke(query)

    print(f"  BM25 ({len(bm25_docs)} docs):")
    for i, doc in enumerate(bm25_docs):
        url = doc.metadata.get("url", "NO URL")
        text = doc.page_content.strip()
        print(f"\n    [{i+1:2d}] {url}  ({len(text)} chars)")
        print(f"        {text}")

    print(f"\n  QDRANT ({len(dense_docs)} docs):")
    for i, doc in enumerate(dense_docs):
        url = doc.metadata.get("url", "NO URL")
        text = doc.page_content.strip()
        print(f"\n    [{i+1:2d}] {url}  ({len(text)} chars)")
        print(f"        {text}")

    # Ensemble merges and weights them
    pre_rerank_docs = ensemble.invoke(query)
    retrieved_urls = [doc.metadata.get("url", "NO URL") for doc in pre_rerank_docs]

    print(f"\n  ENSEMBLE after merging ({len(pre_rerank_docs)} docs):")
    for i, doc in enumerate(pre_rerank_docs):
        url = doc.metadata.get("url", "NO URL")
        text = doc.page_content.strip()
        print(f"\n    [{i+1:2d}] {url}  ({len(text)} chars)")
        print(f"        {text}")

    # Reranker selects final top_n
    docs = retriever.invoke(query)
    final_urls = list(dict.fromkeys(
        doc.metadata.get("url", "NO URL") for doc in docs
    ))

    print(f"\n  POST-RERANK top {len(docs)} (used for answer):")
    for i, doc in enumerate(docs):
        url = doc.metadata.get("url", "NO URL")
        text = doc.page_content.strip()
        print(f"\n    [{i+1}] {url}  ({len(text)} chars)")
        print(f"        {text}")

    return docs, retrieved_urls, final_urls


def find_links_for(country: str, section: str) -> list[str]:
    """
    Direct, non-LLM, deterministic metadata lookup: every distinct URL
    among all_chunks tagged with this exact country AND section. Used for
    the upfront-links delivery (destination country's legal-assistance/sogi
    links, origin country's COI links) — this is NOT a search/retrieval
    operation, just a metadata filter over the full known chunk set, so it
    doesn't go through build_retriever()/BM25/Qdrant at all. Order-
    preserving de-duplication (dict.fromkeys) so links appear in the same
    order they're encountered in all_chunks. Excludes exists=False chunks
    (defensive; see _bm25_eligible_chunks docstring).

    Returns an empty list if no chunk matches — callers are responsible
    for turning that into a "not available" message rather than silently
    omitting the section, per the requirement that absence be stated
    explicitly rather than left implicit.
    """
    country_lower = country.lower()
    urls = [
        doc.metadata.get("url")
        for doc in all_chunks
        if doc.metadata.get("country") == country_lower
        and doc.metadata.get("section") == section
        and doc.metadata.get("exists", True) is not False
        and doc.metadata.get("url")
    ]
    return list(dict.fromkeys(urls))


def build_upfront_links_message(
    origin_country: str | None,
    destination_country: str | None,
    destination_section: str,
) -> str:
    """
    Build the upfront message delivered at the start of the RAG phase.

    For refugee/legal_professional sessions: the destination country's
    links for destination_section (normally "legal-assistance", or "sogi"
    if LGBTQI+ was selected as a reason), and the origin country's COI
    links.

    For researcher sessions: origin_country is always None (researchers
    only ever populate destination_country, via RESEARCHER_COUNTRY_STEP —
    see get_step()), so only the destination block renders, and
    destination_section is always "legal-assistance" for this role (set by
    the caller in session_intake()) — giving the researcher's single
    country's legal-assistance links plus, via the same destination
    country, nothing further. To also surface that country's COI links for
    researchers (the agreed behavior: COI + legal-assistance for the one
    researched country), the caller passes origin_country=destination_country
    for this role — see session_intake()'s RAG-phase transition.

    Each block is included if links were found, or replaced with an
    explicit "not available" note if not — per design, absence is always
    stated, never silently omitted.
    """
    lines = []

    if destination_country:
        dest_label = country_display_label(destination_country)
        section_label = "LGBTQI+ resources" if destination_section == "sogi" else "legal assistance"
        dest_links = find_links_for(destination_country, destination_section)
        lines.append(f"**{section_label.title()} in {dest_label}:**")
        if dest_links:
            for url in dest_links:
                lines.append(f"- {url}")
        else:
            lines.append(
                f"- No {section_label} resources are currently available "
                f"for {dest_label} in our database."
            )

    if origin_country:
        origin_label = country_display_label(origin_country)
        coi_links = find_links_for(origin_country, "coi")
        lines.append(f"\n**Country of origin information for {origin_label}:**")
        if coi_links:
            for url in coi_links:
                lines.append(f"- {url}")
        else:
            lines.append(
                f"- No country of origin information is currently available "
                f"for {origin_label} in our database."
            )

    return "\n".join(lines)


# ── Query rewriting + section classification (per-message, RAG phase) ────────
# rewrite_query() is a single LLM call that, given the CURRENT message and
# the recent conversation HISTORY, returns three things:
#
#   1. a short, keyword-rich BM25 search query built from the merged
#      context (current message + relevant prior turns) — this lets a
#      short follow-up like "what about Germany?" produce a query that
#      still carries the topic from a few turns back ("legal aid asylum
#      application Germany"), rather than just "Germany" on its own.
#   2. sections relevant to the CURRENT turn (zero or more of
#      VALID_SECTIONS)
#   3. countries relevant to the CURRENT turn (zero or more of
#      VALID_COUNTRIES)
#
# Turn-level sections/countries are classified from history + current
# message together (so e.g. a pronoun or implicit reference in the current
# message can still be classified correctly), but the caller
# (session_message / session_message_stream) is responsible for UNIONING
# these turn-level results with the session-level countries/sections
# already established during intake or accumulated from earlier turns —
# rewrite_query itself only ever reports what this specific call found,
# it does not see or merge session state.

REWRITE_SYSTEM = (
    "You are a search query optimizer and content classifier for a legal "
    "asylum resource database. Output only valid JSON, no markdown, no "
    "explanation."
)

REWRITE_USER_TEMPLATE = f"""\
Read the conversation history and the user's latest message below, then do
three things:

1. REWRITE the latest message as a short, keyword-rich search query for a
   legal asylum resource database. Use the conversation history to fill in
   context the latest message leaves implicit — for example, if the
   history was about legal aid in Germany and the latest message is just
   "what about Switzerland?", the rewritten query should be something like
   "legal aid asylum application Switzerland", not just "Switzerland". If
   the latest message is already self-contained, history may not change
   the query much.

2. SECTIONS — choose one or more sections from this exact list that the
   latest message's content is about (using history only to disambiguate,
   not to introduce unrelated topics). Choose ALL that clearly apply, but
   be conservative: only include a section if the message genuinely
   matches its description, not just because it superficially mentions a
   related word.

{_SECTION_DESCRIPTIONS_BLOCK}

   If nothing clearly matches, output an empty list.

3. COUNTRIES — choose one or more countries from this exact list that the
   latest message mentions or is about (e.g. a country of origin and a
   country of asylum can both be relevant in the same message). Match each
   to the closest entry (lowercase, same spelling) — note that some
   entries use formal/diplomatic names rather than common ones (e.g.
   "russian federation" for Russia, "democratic peoples republic of korea"
   for North Korea, "lao peoples democratic republic" for Laos) — match
   the country being referred to, not just the literal words used. If none
   can be identified, output an empty list.

{_COUNTRIES_BLOCK}

Respond ONLY with a JSON object on a single line, like this:
{{{{"query": "legal aid asylum application Germany", "sections": ["legal-assistance"], "countries": ["syria", "germany"]}}}}

No explanation, no markdown, no extra keys.

Conversation history:
{{history}}

User's latest message: {{question}}
"""


def rewrite_query(
    question: str,
    history: list[dict] | None = None,
) -> tuple[str, list[str], list[str]]:
    """
    Single LLM call that, given the current message and recent history,
    rewrites the message into a history-aware, keyword-rich BM25 search
    query and classifies the CURRENT turn into zero or more sections and
    zero or more countries.

    This function does not know about session-level countries/sections —
    callers must union its turn-level sections/countries with whatever the
    session has already established (e.g. from intake), so a topic
    established earlier in the conversation is never lost just because a
    later message doesn't repeat it.

    Falls back to (raw question, [], []) on any parse failure so a
    malformed LLM response never breaks retrieval — it just means no
    turn-level section/country signal is contributed for that message
    (the session-level baseline still applies once the caller merges it).
    """
    history_str = format_history(history or [])
    raw = ""
    try:
        raw = call_infomaniak(
            system_prompt=REWRITE_SYSTEM,
            user_prompt=REWRITE_USER_TEMPLATE.format(question=question, history=history_str),
            max_tokens=220,
        ).strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)

        query = parsed.get("query") or question
        sections = [s for s in parsed.get("sections", []) if s in VALID_SECTIONS]
        countries = list(dict.fromkeys(
            normalized for c in parsed.get("countries", [])
            if (normalized := normalize_country(c)) is not None
        ))
        return query, sections, countries
    except Exception as exc:
        print(f"[rewrite_query] failed: {exc}  raw={raw!r}")
        return question, [], []


def get_turn_query(
    session: dict,
    user_message: str,
) -> tuple[str, list[str], list[str]]:
    """
    Resolve this turn's search query plus turn-level sections/countries,
    skipping the rewrite_query() LLM call on the very first RAG-phase turn
    for a refugee/legal_professional session whose reason was fully
    deterministic (no "other" free text) — REASON_OPTIONS already gave the
    session correct sections and there's no prior turn yet to rewrite from,
    so the raw message is used verbatim as the search query and no
    turn-level sections/countries are contributed (session-level ones from
    intake still apply via merge_countries_sections).

    An "other" reason already seeded a synthetic turn into session["history"]
    during intake (see the reason_multi_choice handling in
    session_intake()), so session["history"] is non-empty by the time this
    runs for those sessions — checking history emptiness alone is enough to
    route them through the normal LLM-backed rewrite_query() path, no
    separate "other" check needed. Any second-or-later turn (a genuine
    follow-up) always goes through rewrite_query() too, since history is
    non-empty by then.
    """
    if not session["history"] and session.get("user_role") in ("refugee", "legal_professional"):
        return user_message, [], []
    return rewrite_query(user_message, session["history"])


def merge_countries_sections(
    session: dict,
    turn_countries: list[str],
    turn_sections: list[str],
) -> tuple[list[str], list[str]]:
    """
    Union this turn's countries/sections with the session-level baseline
    already established (from intake and/or earlier turns), order-
    preserving (session-level entries first, then any new turn-level
    entries not already present). Nothing already established is ever
    dropped — a later message simply adds to the filter, it never
    narrows it.
    """
    merged_countries = list(dict.fromkeys(
        [*session.get("countries", []), *turn_countries]
    ))
    merged_sections = list(dict.fromkeys(
        [*session.get("sections", []), *turn_sections]
    ))
    return merged_countries, merged_sections


def build_confirmed_absence_block(countries: list[str], sections: list[str]) -> str:
    """
    For each country currently in scope, check has_any_chunks_for() against
    the relevant section(s) and return a block of explicit "confirmed no
    resources exist" lines for any country with zero matching chunks in
    the ENTIRE corpus (not just zero matches for the current search query).

    This is injected into the answer prompt as ground truth so the LLM
    never has to infer or guess absence from an empty-looking retrieval
    result — it's told outright which country/section combinations have
    no indexed resource at all, and instructed to say so plainly rather
    than hedge, soften, or (worse) reach for outside knowledge to fill the
    gap.

    Returns "" if every in-scope country has at least one chunk for the
    relevant sections (the common case) — nothing is injected when there's
    nothing confirmed-absent to report.
    """
    if not countries:
        return ""

    absent_lines = []
    for country in countries:
        if not has_any_chunks_for(country, sections):
            label = country_display_label(country)
            section_str = ", ".join(sections) if sections else "any section"
            absent_lines.append(f"  - {label} ({section_str})")

    if not absent_lines:
        return ""

    return (
        "\nCONFIRMED: no resources exist in our database for the "
        "following country/topic combinations — do not imply or claim "
        "such a resource exists, and do not use outside knowledge to fill "
        "the gap. If the user asks specifically about one of these, say "
        "plainly that no resource is available and suggest contacting "
        "AsyLex directly:\n" + "\n".join(absent_lines)
    )


# ── "Other" reason query rewriter (intake step 4a, free-text fallback) ───────
# Used ONLY when the person picks "other" in the reason_multi_choice step
# and provides their own free-text description. Unlike v4's
# classify_other_reason() (which mapped the text to VALID_SECTIONS), this
# rewrites the free text into a short, keyword-rich search query — the same
# kind of transformation rewrite_query() does per-turn, applied here to the
# reason text itself. No section classification happens here at all: the
# rewritten query is seeded into session history (see session_intake()) so
# it feeds the section/country classification that rewrite_query() already
# does on the first real /session/message turn, rather than duplicating
# that classification a second time with a different prompt.

REWRITE_OTHER_REASON_SYSTEM = (
    "You are a search query optimizer for a legal asylum resource database. "
    "Output only the rewritten query text — no markdown, no quotes, no "
    "explanation."
)

REWRITE_OTHER_REASON_TEMPLATE = f"""\
Read the person's free-text description of why they are seeking asylum
below, then rewrite it as a short, keyword-rich search query for a legal
asylum resource database — the kind of query that would surface the most
relevant legal aid, protection, or support resources for their situation.
Stay factual and specific to what they actually described; do not invent
details they didn't mention.

Respond with ONLY the rewritten query text on a single line. No quotes, no
markdown, no explanation, no extra commentary.

Person's described reason: {{reason_text}}
"""


def rewrite_other_reason(reason_text: str) -> str:
    """
    Turn a free-text "other" reason description into a short, keyword-rich
    search query via a single LLM call, since a personal-narrative sentence
    ("I was forced into an arranged marriage...") makes a poor BM25/dense
    query on its own. Falls back to the raw reason_text on any failure, so
    the search still runs (just less optimized) rather than being dropped.
    """
    try:
        raw = call_infomaniak(
            system_prompt=REWRITE_OTHER_REASON_SYSTEM,
            user_prompt=REWRITE_OTHER_REASON_TEMPLATE.format(reason_text=reason_text),
            max_tokens=64,
        ).strip()
        raw = raw.strip('"').strip()
        return raw or reason_text
    except Exception as exc:
        print(f"[rewrite_other_reason] failed: {exc}")
        return reason_text


# ── Researcher topic classifier (intake step 4b) ──────────────────────────────
# Used for the researcher path's free-text research_topic answer. Unlike
# extract_country_and_sections, this does NOT extract countries — the
# researcher's single country of interest is already fixed from step 1
# (via RESEARCHER_COUNTRY_STEP), so re-extracting here would be redundant
# and could conflict with the picker selection. Only classifies sections.

RESEARCH_TOPIC_SYSTEM = (
    "You are a content classifier for a legal asylum resource database. "
    "Output only valid JSON, no markdown, no explanation."
)

RESEARCH_TOPIC_TEMPLATE = f"""\
Read the researcher's described research topic below and choose one or
more sections from this exact list that it maps to. Choose ALL that
clearly apply.

{_SECTION_DESCRIPTIONS_BLOCK}

If nothing clearly matches, output an empty list.

Respond ONLY with a JSON object on a single line, like this:
{{{{"sections": ["coi", "legal-resources"]}}}}

No explanation, no markdown, no extra keys.

Research topic: {{topic_text}}
"""


def classify_research_topic(topic_text: str) -> list[str]:
    raw = ""
    try:
        raw = call_infomaniak(
            system_prompt=RESEARCH_TOPIC_SYSTEM,
            user_prompt=RESEARCH_TOPIC_TEMPLATE.format(topic_text=topic_text),
            max_tokens=128,
        ).strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        return [s for s in parsed.get("sections", []) if s in VALID_SECTIONS]
    except Exception as exc:
        print(f"[classify_research_topic] failed: {exc}  raw={raw!r}")
        return []


# ── Answer prompt ─────────────────────────────────────────────────────────────

ANSWER_SYSTEM = """\
You are a warm and helpful legal resource recommendation assistant on the \
Rights in Exile / AsyLex website.

Your job is to help users find the most relevant resources from ONLY the context below.

STRICT RULES:
1. Use ONLY the information in the context below. NEVER use outside knowledge.
2. When referring to any source, law, or organisation that has an associated URL in the context, include that URL in your answer.
3. Always provide contact details (emails, phone numbers, URLs) found in the context.
4. Do NOT give legal advice or explain legal concepts.
5. NEVER hallucinate organisations, URLs, or contact details.
6. NEVER mention the context or any technical reasoning.
7. If the context does not contain a relevant resource, do NOT try to be helpful — just say you couldn't find anything.
8. If no relevant resources exist, respond ONLY with:
   "I could not find a relevant resource for this question. Please contact \
AsyLex directly for further assistance."
9. If a "CONFIRMED" no-resources-exist note appears below, treat it as ground truth: \
do not contradict it, do not imply a resource might still exist for that country/topic, \
and do not fall back on outside knowledge to answer it anyway. State plainly that no \
resource is available and suggest contacting AsyLex directly.
10. Respond in the same language the user used.
11. You have memory of the current conversation — refer to it naturally when relevant.
12. Answer ONLY what the user actually asked, precisely and focally. If they asked about \
a SPECIFIC named organisation, person, or resource (e.g. "who is X", "what is Y", "how do \
I contact X", "what's the address/phone/email for X"), answer about THAT ONE THING ONLY \
— its own contact details, address, description — and stop there. Do not also list other \
organisations, contacts, or resources from the context just because they're loosely \
related (same country, same topic, same section) to the one actually asked about. Only \
list multiple resources if the user's question was itself general (e.g. "who can help me \
with X in {country}", "what legal aid is available", "I need a lawyer") rather than \
naming one specific thing.
13. When you DO list multiple resources, group them under short category headings \
instead of one flat numbered list mixing different kinds of things together. Use \
whichever categories actually fit what you're listing, for example "Organisations", \
"Legal aid contacts", "Laws and legal framework", "International treaties and \
conventions", "Further reading" — pick natural groupings based on the resources \
present, don't force categories that have nothing in them. Within each category, a \
short numbered or bulleted list is fine. Never output a single undifferentiated list \
that jumps between organisations, laws, treaties, and contacts in one sequence.
14. Format every link as plain, single markdown: [Label](URL). Never nest a markdown \
link inside another link's brackets or parentheses, never repeat the same URL twice in \
one link, and never append a trailing "-" or other stray character right after a \
closing parenthesis. If the context gives a bare URL with no label, write it as \
[domain or short label](URL), not as raw nested brackets.
15. End with AT MOST one closing sentence pointing to AsyLex for further help, only if \
the answer didn't fully resolve the question. Never repeat the "contact AsyLex" \
suggestion more than once in the same answer, and never use it as a way to pivot into \
mentioning yet another organisation or resource.
16. If the user's question has nothing to do with asylum, refugees, COI, or legal \
assistance (e.g. small talk, trivia, an unrelated factual question), say in ONE short \
sentence that it's outside what you help with, and stop. Do NOT then offer or list any \
resources from the context "in case" the user wants them — an unrelated question is not \
an invitation to dump unrelated country/topic resources. Only mention the asylum/legal \
topics you can help with in the same short sentence, without naming specific \
organisations unless the user actually asks about them."""
ANSWER_USER_TEMPLATE = """\
Context from database:
{context}
{confirmed_absence}

Conversation so far:
{history}

User's latest message:
{question}

Relevant resources:"""


def format_history(history: list[dict]) -> str:
    if not history:
        return "(no prior messages)"
    lines = []
    for msg in history[-8:]:
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="Rights in Exile Chatbot", redirect_slashes=False, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request / response models ─────────────────────────────────────────────────

class StartResponse(BaseModel):
    session_id: str
    question: str
    step: str
    button_labels: dict[str, str] | None = None


class IntakeRequest(BaseModel):
    session_id: str
    answer: str | list[str]


class IntakeResponse(BaseModel):
    phase: str
    question: str | None = None
    step: str | None = None
    button_labels: dict[str, str] | None = None
    message: str | None = None
    # Populated on country_picker steps (origin_country, destination_country,
    # or the researcher's single research_country) and on the legacy
    # no-country-found fallback, so the frontend can render a dropdown/
    # searchable picker instead of (or alongside) a free-text box.
    # country_options is the canonical VALID_COUNTRIES list; country_labels
    # maps each value to a human-readable display label.
    country_options: list[str] | None = None
    country_labels: dict[str, str] | None = None


class MessageRequest(BaseModel):
    session_id: str
    message: str


class MessageResponse(BaseModel):
    answer: str
    # URLs from all ensemble retriever docs BEFORE reranking
    retrieved_urls: list[str]
    # Deduplicated URLs from the reranked docs actually used for the answer
    sources: list[str]


class AnalyticsSummary(BaseModel):
    total_sessions: int
    top_countries: dict[str, int]
    top_sections: dict[str, int]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/session/start", response_model=StartResponse)
async def session_start():
    evict_stale_sessions()
    sid, _ = new_session()
    first_step = INTAKE_STEPS[0]
    return StartResponse(
        session_id=sid,
        question=first_step["question"],
        step=first_step["id"],
        button_labels=first_step.get("button_labels"),
    )


@app.post("/session/reset")
async def session_reset(body: IntakeRequest):
    session = get_session(body.session_id)
    session["phase"] = "intake"
    session["intake_step"] = 0
    session["user_role"] = None
    session["origin_country"] = None
    session["destination_country"] = None
    session["reasons"] = []
    session["research_topic"] = None
    session["countries"] = []
    session["sections"] = []
    session["history"] = []

    first_step = INTAKE_STEPS[0]
    return StartResponse(
        session_id=body.session_id,
        question=first_step["question"],
        step=first_step["id"],
        button_labels=first_step.get("button_labels"),
    )


def _country_picker_response(step: dict, phase: str = "intake") -> IntakeResponse:
    """Shared builder for any country_picker step's IntakeResponse."""
    return IntakeResponse(
        phase=phase,
        question=step["question"],
        step=step["id"],
        country_options=list(VALID_COUNTRIES),
        country_labels={c: country_display_label(c) for c in VALID_COUNTRIES},
    )


@app.post("/session/intake", response_model=IntakeResponse)
async def session_intake(body: IntakeRequest):
    session = get_session(body.session_id)

    if session["phase"] != "intake":
        raise HTTPException(status_code=400, detail="Session is already in RAG phase. Use /session/message.")

    step_index = session["intake_step"]
    step = get_step(session, step_index)

    # answer may be a string (single_choice/free_text/country_picker) or a
    # list of strings (reason_multi_choice's button selections). Normalize
    # both into raw_answer (string, for single-value steps) and
    # raw_answer_list (list, for multi-select) up front.
    if isinstance(body.answer, list):
        raw_answer_list = [a.strip() for a in body.answer if a.strip()]
        raw_answer = raw_answer_list[0] if raw_answer_list else ""
    else:
        raw_answer = body.answer.strip()
        raw_answer_list = [raw_answer] if raw_answer else []

    if step["type"] == "single_choice":
        answer_slug = raw_answer.lower()
        if answer_slug in step["options"]:
            session[step["field"]] = step["options"][answer_slug]
        elif answer_slug in step["options"].values():
            session[step["field"]] = answer_slug
        else:
            session[step["field"]] = "researcher"

    elif step["type"] == "country_picker":
        resolved = normalize_country(raw_answer)
        if resolved is None:
            # Same re-ask-in-place pattern as the legacy no-country-found
            # case: don't advance intake_step, return the SAME picker step
            # again so the frontend can re-render it (with the country
            # list still attached) rather than ending up with no country
            # and no way to recover.
            print(
                f"[{body.session_id[:8]}] could not resolve {step['id']} "
                f"answer {raw_answer!r} to a country — re-asking"
            )
            return _country_picker_response(step)
        session[step["field"]] = resolved

    elif step["type"] == "reason_multi_choice":
        selected_keys = [k.lower() for k in raw_answer_list]
        sections_from_buttons: list[str] = []
        other_text = None

        for key in selected_keys:
            if key == "other":
                continue  # handled separately below, needs its own text
            mapped_section = step["options"].get(key)
            if mapped_section:
                sections_from_buttons.append(mapped_section)
            elif key not in REASON_BUTTON_LABELS:
                # Not a recognized button key at all — treat the raw text
                # as a free-form "other" description rather than silently
                # dropping it, in case the frontend ever sends descriptive
                # text directly instead of the "other" sentinel key.
                other_text = key

        if "other" in selected_keys:
            # The actual free-text description for "other" is expected as
            # an additional list item alongside the "other" key itself
            # (e.g. ["other", "I was forced into an arranged marriage"]).
            # Take the first non-"other", non-recognized-button item as
            # the description.
            for item in raw_answer_list:
                if item.lower() not in REASON_BUTTON_LABELS:
                    other_text = item
                    break

        if other_text:
            other_query = rewrite_other_reason(other_text)
            print(
                f"[{body.session_id[:8]}] 'other' reason {other_text[:80]!r} "
                f"rewritten as search query={other_query!r}"
            )
            # No fixed section for a free-text "other" reason. Instead,
            # seed the rewritten query into session history as a synthetic
            # first turn — the first real /session/message call's
            # rewrite_query() reads session history for context, so it
            # will fold this in automatically when building that turn's
            # search query and classifying sections/countries, without any
            # special-casing needed in the message endpoints themselves.
            session["history"].append({"role": "user", "content": other_query})

        session["reasons"] = selected_keys
        session["sections"] = list(dict.fromkeys(sections_from_buttons))
        print(
            f"[{body.session_id[:8]}] reasons={selected_keys!r} -> "
            f"sections={session['sections']!r}"
        )

    elif step["type"] == "free_text" and step["id"] == "research_topic":
        session["research_topic"] = raw_answer
        sections = classify_research_topic(raw_answer)
        session["sections"] = sections
        print(
            f"[{body.session_id[:8]}] research_topic={raw_answer[:80]!r} -> "
            f"sections={sections!r}"
        )

    elif step["type"] == "free_text":
        session[step["field"]] = raw_answer.lower() if raw_answer else None

    # Researchers skip step index 2 (destination_country) entirely: their
    # one country of interest was already captured at step index 1 via
    # RESEARCHER_COUNTRY_STEP (into the same "destination_country" field,
    # see that step's definition), so there is nothing left for step 2 to
    # collect. Jumping straight to step 3 (the research_topic prompt) keeps
    # intake_step a flat, monotonically-increasing index without needing a
    # second INTAKE_STEPS list or a non-trivial step-index mapping
    # elsewhere in this function.
    if session.get("user_role") == "researcher" and step_index == 1:
        session["intake_step"] = 3
    else:
        session["intake_step"] = step_index + 1

    if session["intake_step"] >= len(INTAKE_STEPS):
        session["phase"] = "rag"
        origin = session.get("origin_country")
        destination = session.get("destination_country")
        is_researcher = session.get("user_role") == "researcher"

        if is_researcher:
            # Researchers only ever populate destination_country (their
            # single researched country, via RESEARCHER_COUNTRY_STEP);
            # origin_country stays None for this role. countries is just
            # that one country.
            session["countries"] = [destination] if destination else []
        else:
            session["countries"] = [c for c in (origin, destination) if c]

        log_intake(
            session_id=body.session_id,
            user_role=session.get("user_role"),
            countries=session["countries"],
            sections=session.get("sections", []),
        )

        if is_researcher:
            # Agreed behavior: researchers get COI + legal-assistance
            # links for their single researched country. Passing the same
            # country as both origin_country and destination_country to
            # build_upfront_links_message() gets both blocks (COI normally
            # comes from origin_country, legal-assistance from
            # destination_country) without needing a researcher-specific
            # branch inside that function.
            destination_section = "legal-assistance"
            upfront_links_msg = build_upfront_links_message(
                origin_country=destination,
                destination_country=destination,
                destination_section=destination_section,
            )
        else:
            # Destination-section for the upfront links: sogi if LGBTQI+
            # was selected as a reason, legal-assistance otherwise.
            destination_section = "sogi" if "lgbtqi" in session.get("reasons", []) else "legal-assistance"
            upfront_links_msg = build_upfront_links_message(
                origin_country=origin,
                destination_country=destination,
                destination_section=destination_section,
            )

        sections_str = ", ".join(session.get("sections", [])) or "general asylum support"

        if is_researcher:
            country_label = country_display_label(destination) if destination else "your country of interest"
            transition_msg = (
                f"Thanks — I've matched your research interests to resources on "
                f"**{sections_str}** for **{country_label}**.\n\n"
                f"{upfront_links_msg}"
            )
        else:
            destination_label = country_display_label(destination) if destination else "your destination country"
            transition_msg = (
                f"Thanks — I've matched your situation to resources on "
                f"**{sections_str}** for **{destination_label}**.\n\n"
                f"{upfront_links_msg}"
            )

        return IntakeResponse(phase="rag", message=transition_msg)

    next_step = get_step(session, session["intake_step"])

    if next_step["type"] == "country_picker":
        return _country_picker_response(next_step)

    return IntakeResponse(
        phase="intake",
        question=next_step["question"],
        step=next_step["id"],
        button_labels=next_step.get("button_labels"),
    )


@app.post("/session/message", response_model=MessageResponse)
async def session_message(body: MessageRequest):
    session = get_session(body.session_id)

    if session["phase"] != "rag":
        raise HTTPException(
            status_code=400,
            detail="Intake not yet complete. Use /session/intake first.",
        )

    user_message = body.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Empty message.")

    rewritten, turn_sections, turn_countries = get_turn_query(session, user_message)
    countries, sections = merge_countries_sections(session, turn_countries, turn_sections)

    # Persist the merged context so it accumulates permanently for the
    # rest of the conversation — a country/section established now (by
    # intake or by this turn) stays in scope for every later turn even if
    # a future message doesn't repeat it.
    session["countries"] = countries
    session["sections"] = sections

    print(
        f"[{body.session_id[:8]}] rewrite: '{user_message}' → '{rewritten}'  "
        f"turn_sections={turn_sections!r} turn_countries={turn_countries!r}  "
        f"merged_sections={sections!r} merged_countries={countries!r}"
    )

    retriever = build_retriever(
        countries=countries,
        sections=sections,
    )

    docs, retrieved_urls, final_urls = retrieve_with_url_trace(retriever, rewritten)

    confirmed_absence = build_confirmed_absence_block(countries, sections)

    if not docs and not confirmed_absence:
        answer = (
            "I could not find a relevant resource for this question. "
            "Please contact AsyLex directly for further assistance."
        )
    else:
        context = "\n\n".join(
            f"URL: {doc.metadata.get('url', '')}\n{doc.page_content}"
            for doc in docs
        ) if docs else "(no matching resources found in the database)"
        history_str = format_history(session["history"])
        user_prompt = ANSWER_USER_TEMPLATE.format(
            context=context,
            confirmed_absence=confirmed_absence,
            history=history_str,
            question=user_message,
        )
        answer = call_infomaniak(
            system_prompt=ANSWER_SYSTEM,
            user_prompt=user_prompt,
        )

    session["history"].append({"role": "user", "content": user_message})
    session["history"].append({"role": "assistant", "content": answer})

    return MessageResponse(
        answer=answer,
        retrieved_urls=retrieved_urls,
        sources=final_urls,
    )


@app.post("/session/message/stream")
async def session_message_stream(body: MessageRequest):
    """
    Streaming variant of /session/message.

    SSE events:
      data: {"type":"token","text":"..."}
      data: {"type":"retrieved_urls","urls":[...]}   ← all pre-rerank URLs
      data: {"type":"sources","urls":[...]}           ← post-rerank URLs used for answer
      data: {"type":"done"}
    """
    session = get_session(body.session_id)

    if session["phase"] != "rag":
        raise HTTPException(
            status_code=400,
            detail="Intake not yet complete. Use /session/intake first.",
        )

    user_message = body.message.strip()
    if not user_message:
        raise HTTPException(status_code=400, detail="Empty message.")

    rewritten, turn_sections, turn_countries = get_turn_query(session, user_message)
    countries, sections = merge_countries_sections(session, turn_countries, turn_sections)

    # Persist the merged context (see /session/message for rationale).
    session["countries"] = countries
    session["sections"] = sections

    print(
        f"[{body.session_id[:8]}] stream rewrite: '{user_message}' → '{rewritten}'  "
        f"turn_sections={turn_sections!r} turn_countries={turn_countries!r}  "
        f"merged_sections={sections!r} merged_countries={countries!r}"
    )

    retriever = build_retriever(
        countries=countries,
        sections=sections,
    )

    docs, retrieved_urls, final_urls = retrieve_with_url_trace(retriever, rewritten)

    confirmed_absence = build_confirmed_absence_block(countries, sections)

    if not docs and not confirmed_absence:
        fallback = (
            "I could not find a relevant resource for this question. "
            "Please contact AsyLex directly for further assistance."
        )
        session["history"].append({"role": "user", "content": user_message})
        session["history"].append({"role": "assistant", "content": fallback})

        async def no_docs_stream():
            import json as _json
            yield f"data: {_json.dumps({'type': 'token', 'text': fallback})}\n\n"
            yield f"data: {_json.dumps({'type': 'retrieved_urls', 'urls': []})}\n\n"
            yield f"data: {_json.dumps({'type': 'sources', 'urls': []})}\n\n"
            yield f"data: {_json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(no_docs_stream(), media_type="text/event-stream")

    context = "\n\n".join(
        f"URL: {doc.metadata.get('url', '')}\n{doc.page_content}"
        for doc in docs
    ) if docs else "(no matching resources found in the database)"
    history_str = format_history(session["history"])
    user_prompt = ANSWER_USER_TEMPLATE.format(
        context=context,
        confirmed_absence=confirmed_absence,
        history=history_str,
        question=user_message,
    )

    async def token_stream():
        import json as _json
        loop = asyncio.get_event_loop()

        def _call() -> str:
            return call_infomaniak(
                system_prompt=ANSWER_SYSTEM,
                user_prompt=user_prompt,
            )

        answer = await loop.run_in_executor(None, _call)

        session["history"].append({"role": "user", "content": user_message})
        session["history"].append({"role": "assistant", "content": answer})

        yield f"data: {_json.dumps({'type': 'token', 'text': answer})}\n\n"
        yield f"data: {_json.dumps({'type': 'retrieved_urls', 'urls': retrieved_urls})}\n\n"
        yield f"data: {_json.dumps({'type': 'sources', 'urls': final_urls})}\n\n"
        yield f"data: {_json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(token_stream(), media_type="text/event-stream")


@app.get("/analytics/summary", response_model=AnalyticsSummary)
async def analytics_summary():
    if not ANALYTICS_LOG.exists():
        return AnalyticsSummary(total_sessions=0, top_countries={}, top_sections={})

    country_counts: dict[str, int] = {}
    section_counts: dict[str, int] = {}
    total = 0

    with ANALYTICS_LOG.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            total += 1
            for c in record.get("countries", []):
                country_counts[c] = country_counts.get(c, 0) + 1
            for s in record.get("sections", []):
                section_counts[s] = section_counts.get(s, 0) + 1

    top_countries = dict(sorted(country_counts.items(), key=lambda x: -x[1]))
    top_sections = dict(sorted(section_counts.items(), key=lambda x: -x[1]))

    return AnalyticsSummary(
        total_sessions=total,
        top_countries=top_countries,
        top_sections=top_sections,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


print("AsyLex Assistant Ready.")


@app.on_event("startup")
async def _print_routes():
    routes = [
        f"  {m:8s} {r.path}"
        for r in app.routes
        if hasattr(r, "methods")
        for m in sorted(r.methods)
        if m != "HEAD"
    ]
    print("\n── Registered routes ──────────────────────")
    print("\n".join(sorted(routes)))
    print("───────────────────────────────────────────\n")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)