"""
chatbot.py  —  FastAPI RAG chatbot with:
  1. Rule-based intake phase (user role + country + section selection)
  2. Analytics logging of intake choices to intake_log.jsonl
  3. Multi-turn conversational RAG (session history via in-memory store)
  4. Qdrant metadata pre-filtering on countries + sections
  5. Role-aware prompt templates (refugee / legal professional / researcher)

Session flow
────────────
  POST /session/start          → returns session_id, sends first intake question
  POST /session/intake         → advance through intake questions; returns next
                                  question or {"phase": "rag", ...} when done
  POST /session/message        → multi-turn RAG; requires session_id + message
  GET  /analytics/summary      → aggregated counts of intake choices
"""

import asyncio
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
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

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


def log_intake(session_id: str, user_role: str | None, countries: list[str], sections: list[str]) -> None:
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


# ── Intake question tree ──────────────────────────────────────────────────────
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

# ── Section taxonomy ──────────────────────────────────────────────────────────
# Confirmed against the actual chunks.pkl metadata produced by
# process_scraped_2.py (single string field per chunk, hyphenated, lowercase).
# Chunks with no section (e.g. the homepage) have section=None and are
# naturally excluded by any section filter (since Qdrant match conditions
# never match a null field).
VALID_SECTIONS: list[str] = [
    "coi",
    "legal-assistance",
    "sogi"
]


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
        "id": "situation",
        "question": (
            "Please describe your situation in a few sentences — for example, "
            "which country you are in (or asking about) and what kind of help "
            "you are looking for. I'll use this to find the most relevant resources."
        ),
        "type": "free_text",
        "field": "situation",
    },
]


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
with open("chunks.pkl", "rb") as f:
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

    Rule: a chunk passes the country check if its country is in the
    requested list OR its country is None/untagged (generic pages stay
    searchable). It's excluded only if it's tagged with a specific country
    that does NOT match. Same rule for sections. If no countries/sections
    were requested, no filtering happens on that axis.
    """
    countries_lower = {c.lower() for c in countries}
    eligible = []
    for doc in all_chunks:
        chunk_country = doc.metadata.get("country")
        if countries_lower and chunk_country is not None and chunk_country.lower() not in countries_lower:
            continue

        chunk_section = doc.metadata.get("section")
        if sections and chunk_section is not None and chunk_section not in sections:
            continue

        eligible.append(doc)
    return eligible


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

    search_kwargs: dict[str, Any] = {"k": 8}
    if must_conditions:
        search_kwargs["filter"] = Filter(must=must_conditions)

    dense = vector_db.as_retriever(search_kwargs=search_kwargs)

    bm25_chunks = _bm25_eligible_chunks(countries, sections)
    bm25 = BM25Retriever.from_documents(bm25_chunks)
    bm25.k = 8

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


# ── Query rewriting + section classification ──────────────────────────────────
# Combined into a single LLM call: rewrite_query() now both rewrites the
# user's message into a short keyword-rich search query AND classifies it
# into zero or more of VALID_SECTIONS. Sections are re-classified on every
# message (not just decided once at intake), so the Qdrant filter adapts as
# the conversation's subject matter shifts.

_SECTIONS_BLOCK = "\n".join(f"  - {s}" for s in VALID_SECTIONS)
_COUNTRIES_BLOCK = "\n".join(f"  - {c}" for c in VALID_COUNTRIES)

REWRITE_SYSTEM = (
    "You are a search query optimizer and content classifier for a legal "
    "asylum resource database. Output only valid JSON, no markdown, no "
    "explanation."
)
REWRITE_USER_TEMPLATE = f"""\
Read the user's message below and do three things:

1. REWRITE it as a short, keyword-rich search query for a legal asylum
   resource database.

2. SECTIONS — choose one or more sections from this exact list that the
   message's content is about. Choose ALL that clearly apply (a message can
   span multiple sections, e.g. a question about LGBTQ asylum conditions in
   a specific country touches both 'sogi' and 'coi'). If nothing matches,
   output an empty list.
{_SECTIONS_BLOCK}

3. COUNTRIES — choose one or more countries from this exact list that the
   message mentions or is about (e.g. a country of origin and a country of
   asylum can both be relevant in the same message). Match each to the
   closest entry (lowercase, same spelling). If none can be identified,
   output an empty list.
{_COUNTRIES_BLOCK}

Respond ONLY with a JSON object on a single line, like this:
{{{{"query": "legal aid asylum application Germany", "sections": ["legal-assistance"], "countries": ["syria", "germany"]}}}}

No explanation, no markdown, no extra keys.

User message: {{question}}
"""


def rewrite_query(question: str) -> tuple[str, list[str], list[str]]:
    """
    Single LLM call that rewrites the message into a keyword-rich search
    query and classifies it into zero or more sections and zero or more
    countries. Falls back to (raw question, [], []) on any parse failure so
    a malformed LLM response never breaks retrieval — it just means no
    section/country filter is applied for that message.
    """
    raw = ""
    try:
        raw = call_infomaniak(
            system_prompt=REWRITE_SYSTEM,
            user_prompt=REWRITE_USER_TEMPLATE.format(question=question),
            max_tokens=220,
        ).strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)

        query = parsed.get("query") or question
        sections = [s for s in parsed.get("sections", []) if s in VALID_SECTIONS]
        countries = [
            c for c in parsed.get("countries", [])
            if c and c.lower() in VALID_COUNTRIES
        ]
        return query, sections, countries
    except Exception as exc:
        print(f"[rewrite_query] failed: {exc}  raw={raw!r}")
        return question, [], []


# ── Answer prompt ─────────────────────────────────────────────────────────────

ANSWER_SYSTEM = """\
You are a warm and helpful legal resource recommendation assistant on the \
Rights in Exile / AsyLex website.

Your job is to help users find the most relevant resources from ONLY the context below.

STRICT RULES:
1. Use ONLY the information in the context below. NEVER use outside knowledge.
2. When referring to any thing (source, law) with a extra url, provide it in the answer.
2. Always provide contact details (emails, phone numbers, URLs).
3. Do NOT give legal advice or explain legal concepts.
4. NEVER hallucinate organisations, URLs, or contact details.
5. NEVER mention the context or any technical reasoning.
6. If the context does not contain a relevant resource, do NOT try to be helpful — just say you couldn't find anything.
7. If no relevant resources exist, respond ONLY with:
   "I could not find a relevant resource for this question. Please contact \
AsyLex directly for further assistance."
8. Respond in the same language the user used.
9. You have memory of the current conversation — refer to it naturally when relevant."""

ANSWER_USER_TEMPLATE = """\
Context from database:
{context}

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


# ── LLM-based country + section extractor (intake) ────────────────────────────

EXTRACT_PROMPT = f"""\
You are a structured-data extractor.  Read the user's situation description and
extract two pieces of information:

1. COUNTRIES — One or more countries relevant to the user's situation (e.g. the
   country they are currently in, the country they are fleeing/originally from,
   or a country they are asking about). Match each to the closest entry in this
   exact list (lowercase, same spelling):
{_COUNTRIES_BLOCK}
   Choose all that clearly apply. If none can be identified, output an empty list.

2. SECTIONS — One or more sections from this exact list that best match what the
   user needs help with:
{_SECTIONS_BLOCK}
   Choose all that clearly apply.  If nothing matches, output an empty list.

Respond ONLY with a JSON object on a single line, like this:
{{{{"countries": ["syria", "germany"], "sections": ["legal-assistance", "coi"]}}}}

No explanation, no markdown, no extra keys.  Use an empty list for countries if none found.

User description: {{situation}}
"""


EXTRACT_SYSTEM = (
    "You are a structured-data extractor. Output only valid JSON, no markdown, "
    "no explanation."
)


def extract_country_and_sections(situation: str) -> tuple[list[str], list[str]]:
    user_prompt = EXTRACT_PROMPT.format(situation=situation)
    raw = ""
    try:
        raw = call_infomaniak(
            system_prompt=EXTRACT_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=256,
        ).strip()
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        countries: list[str] = [
            c for c in parsed.get("countries", [])
            if c and c.lower() in VALID_COUNTRIES
        ]
        sections: list[str] = [
            s for s in parsed.get("sections", [])
            if s in VALID_SECTIONS
        ]
        return countries, sections
    except Exception as exc:
        print(f"[extract_country_and_sections] failed: {exc}  raw={raw!r}")
        return [], []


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
    answer: str


class IntakeResponse(BaseModel):
    phase: str
    question: str | None = None
    step: str | None = None
    button_labels: dict[str, str] | None = None
    message: str | None = None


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


@app.post("/session/intake", response_model=IntakeResponse)
async def session_intake(body: IntakeRequest):
    session = get_session(body.session_id)

    if session["phase"] != "intake":
        raise HTTPException(status_code=400, detail="Session is already in RAG phase. Use /session/message.")

    step_index = session["intake_step"]
    step = INTAKE_STEPS[step_index]
    answer = body.answer.strip()

    if step["id"] == "situation":
        countries, sections = extract_country_and_sections(answer)
        session["countries"] = countries
        session["sections"] = sections
        print(
            f"[{body.session_id[:8]}] extracted countries={countries!r} "
            f"sections={sections!r} from situation: {answer[:80]!r}"
        )

        if not countries:
            # No country could be identified from the free-text situation
            # description. Per design: do NOT advance intake_step — stay on
            # this same "situation" step and re-ask, looping indefinitely
            # until a recognizable country comes back. This only applies
            # at intake; later /session/message turns rely on their own
            # per-message country classification instead of blocking.
            print(
                f"[{body.session_id[:8]}] no country found — re-asking "
                f"situation question, intake_step NOT advanced"
            )
            retry_question = (
                "I couldn't identify a specific country from what you "
                "shared. Could you tell me clearly — for example, the "
                "country you're currently in or applying for asylum in "
                "(your destination country), and if relevant, the country "
                "you originally came from or are fleeing (your origin "
                "country)? This helps me find the right country-specific "
                "resources."
            )
            return IntakeResponse(
                phase="intake",
                question=retry_question,
                step=step["id"],
            )

    elif step["type"] == "single_choice":
        answer_slug = answer.strip().lower()
        if answer_slug in step["options"]:
            session[step["field"]] = step["options"][answer_slug]
        elif answer_slug in step["options"].values():
            session[step["field"]] = answer_slug
        else:
            session[step["field"]] = "researcher"

    elif step["type"] == "free_text":
        session[step["field"]] = answer.lower() if answer else None

    elif step["type"] == "multi_choice":
        selected_keys = [k.strip() for k in answer.split(",")]
        selected_sections = [
            step["options"][k]
            for k in selected_keys
            if k in step["options"]
        ]
        if not selected_sections and answer:
            selected_sections = [answer.lower()]
        session[step["field"]] = selected_sections

    session["intake_step"] = step_index + 1

    if session["intake_step"] >= len(INTAKE_STEPS):
        session["phase"] = "rag"
        log_intake(
            session_id=body.session_id,
            user_role=session.get("user_role"),
            countries=session.get("countries", []),
            sections=session.get("sections", []),
        )
        raw_countries = session.get("countries", [])
        raw_sections = session.get("sections", [])
        section_labels = {
            "coi":                   "country of origin information",
            "legal-assistance":      "legal assistance",
            "sogi":                  "LGBTQI+ support"
        }
        sections_str = (
            ", ".join(section_labels.get(s, s) for s in raw_sections)
            or "general asylum support"
        )
        # raw_countries is guaranteed non-empty here: the situation step
        # above never advances intake_step (and therefore never reaches
        # this block) until extract_country_and_sections returns at least
        # one country.
        countries_str = ", ".join(c.title() for c in raw_countries)
        transition_msg = (
            f"I've matched your situation to resources on "
            f"**{sections_str}** in **{countries_str}**. "
        )
        return IntakeResponse(phase="rag", message=transition_msg)

    next_step = INTAKE_STEPS[session["intake_step"]]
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

    rewritten, sections, countries = rewrite_query(user_message)
    print(f"[{body.session_id[:8]}] rewrite: '{user_message}' → '{rewritten}'  sections={sections!r}  countries={countries!r}")

    retriever = build_retriever(
        countries=countries,
        sections=sections,
    )

    docs, retrieved_urls, final_urls = retrieve_with_url_trace(retriever, rewritten)

    if not docs:
        answer = (
            "I could not find a relevant resource for this question. "
            "Please contact AsyLex directly for further assistance."
        )
    else:
        context = "\n\n".join(
            f"URL: {doc.metadata.get('url', '')}\n{doc.page_content}"
            for doc in docs
        )
        history_str = format_history(session["history"])
        user_prompt = ANSWER_USER_TEMPLATE.format(
            context=context,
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

    rewritten, sections, countries = rewrite_query(user_message)
    print(f"[{body.session_id[:8]}] stream rewrite: '{user_message}' → '{rewritten}'  sections={sections!r}  countries={countries!r}")

    retriever = build_retriever(
        countries=countries,
        sections=sections,
    )

    docs, retrieved_urls, final_urls = retrieve_with_url_trace(retriever, rewritten)

    if not docs:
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
    )
    history_str = format_history(session["history"])
    user_prompt = ANSWER_USER_TEMPLATE.format(
        context=context,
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
