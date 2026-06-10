"""
chatbot.py  —  FastAPI RAG chatbot with:
  1. Rule-based intake phase (user role + country + topic selection)
  2. Analytics logging of intake choices to intake_log.jsonl
  3. Multi-turn conversational RAG (session history via in-memory store)
  4. Qdrant metadata pre-filtering on countries + topics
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


def log_intake(session_id: str, user_role: str | None, country: str | None, topics: list[str]) -> None:
    """Append one JSON line per completed intake to intake_log.jsonl."""
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "session_id": session_id,
        "user_role": user_role,
        "country": country,
        "topics": topics,
    }
    with ANALYTICS_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")


# ── Intake question tree ──────────────────────────────────────────────────────
# Each step has an id, question text, options list, and the metadata field it maps to.
# 'free_text' steps accept any string and tag it as-is.
# 'multi' steps allow the user to send comma-separated option ids.

# ── Valid metadata values (derived from scraped_data.json) ───────────────────
# These are the exact strings stored in Qdrant chunk metadata.  The LLM
# extractor is constrained to return only values from these lists so that
# Qdrant pre-filters always match real data.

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

VALID_TOPICS: list[str] = [
    "asylum_procedure",
    "coi_country_of_origin",
    "detention",
    "family_reunification",
    "healthcare",
    "interpreters_and_translators",
    "legal_assistance",
    "lgbtqi",
    "mental_health",
    "organisations_directory",
    "regional_human_rights",
    "statelessness",
    "unaccompanied_minors",
    "work_and_education",
]


INTAKE_STEPS = [
    {
        "id": "user_role",
        # Question text is shown in the chat bubble above the buttons.
        # The HTML renders this step as clickable button chips rather than
        # a free-text textarea, so the numbered list is omitted here.
        "question": (
            "Welcome to the Rights in Exile Assistant.\n\n"
            "To help me give you the most useful information, could you tell me "
            "who you are?"
        ),
        "type": "single_choice",
        # Keys are the slug values the HTML sends directly (no number mapping).
        "options": {
            "refugee": "refugee",
            "legal_professional": "legal_professional",
            "researcher": "researcher",
        },
        # Human-readable labels rendered as buttons in the HTML.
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
        # This field is special: the intake handler passes the answer through
        # the LLM extractor and populates both `country` and `topics` on the
        # session.  It does NOT store the raw text anywhere.
        "field": "situation",
    },
]


# ── In-memory session store ───────────────────────────────────────────────────
# Structure per session_id:
# {
#   "phase": "intake" | "rag",
#   "intake_step": int,          # index into INTAKE_STEPS
#   "country": str | None,
#   "topics": list[str],
#   "history": [                 # LLM conversation history for multi-turn
#       {"role": "user"|"assistant", "content": str}, ...
#   ]
# }
SESSIONS: dict[str, dict[str, Any]] = {}

SESSION_TTL = 3600  # seconds; sessions older than this are evicted
SESSION_TIMESTAMPS: dict[str, float] = {}


def new_session() -> tuple[str, dict]:
    sid = str(uuid.uuid4())
    session = {
        "phase": "intake",
        "intake_step": 0,
        "user_role": None,   # "refugee" | "legal_professional" | "researcher"
        "country": None,
        "topics": [],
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

# ── Infomaniak / Apertus API client ───────────────────────────────────────────
# Set these in your environment:
#   export INFOMANIAK_API_KEY="your-token"
#   export INFOMANIAK_PRODUCT_ID="your-product-id"  (GET /1/ai to retrieve it)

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
    """Fast local token estimate using tiktoken (cl100k_base)."""
    enc = tiktoken.get_encoding("cl100k_base")
    return len(enc.encode(text))


def call_infomaniak(
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 1024,
) -> str:
    """
    Call the Infomaniak OpenAI-compatible chat-completions endpoint and return
    the assistant reply as a string.  Logs actual token usage to stdout.
    """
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


# ── Retriever builder (called per query, applies metadata pre-filter) ─────────

def build_retriever(country: str | None, topics: list[str]) -> ContextualCompressionRetriever:
    """
    Build a hybrid BM25 + dense retriever pre-filtered by country and topics.

    Qdrant filter logic:
      - If a country was specified, prefer chunks whose metadata.countries
        contains that country.  We do a soft filter: if the filtered set is
        empty we fall back to unfiltered to avoid dead ends.
      - Topics filter works the same way.

    BM25 is always built from the full chunk set (it has no filter API),
    so the filtering only applies to the dense retriever side.  The reranker
    then selects the best 4 across both lists.
    """
    # Build Qdrant filter dict for LangChain
    must_conditions = []

    if country:
        must_conditions.append({
            "key": "metadata.countries",
            "match": {"value": country.lower()},
        })

    if topics:
        # OR across selected topics: at least one must match
        topic_conditions = [
            {"key": "metadata.topics", "match": {"value": t}}
            for t in topics
        ]
        if topic_conditions:
            must_conditions.append({"should": topic_conditions})

    search_kwargs: dict[str, Any] = {"k": 8}
    if must_conditions:
        # search_kwargs["filter"] = {"must": must_conditions}
        search_kwargs["filter"] = Filter(
            must=must_conditions
)

    # Try filtered; if it returns nothing, fall back silently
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


# ── Query rewriting ───────────────────────────────────────────────────────────

REWRITE_SYSTEM = (
    "You are a search query optimizer for a legal asylum resource database. "
    "Rewrite user messages as short, keyword-rich search queries."
)
REWRITE_USER_TEMPLATE = (
    "Rewrite the user message below as a short, keyword-rich search query for a "
    "legal asylum resource database.\n"
    "Return ONLY the rewritten query — no explanation, no preamble.\n\n"
    "User message: {question}\n"
    "Rewritten query:"
)


def rewrite_query(question: str) -> str:
    return call_infomaniak(
        system_prompt=REWRITE_SYSTEM,
        user_prompt=REWRITE_USER_TEMPLATE.format(question=question),
        max_tokens=128,
    ).strip()


# ── Answer prompt ─────────────────────────────────────────────────────────────

ANSWER_SYSTEM = """\
You are a warm and helpful legal resource recommendation assistant on the \
Rights in Exile / AsyLex website.

Your job is to help users find the most relevant resources from ONLY the context below.

STRICT RULES:
1. Use ONLY the information in the context below. NEVER use outside knowledge.
2. NEVER provide contact details (emails, phone numbers, URLs).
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
    for msg in history[-8:]:   # keep last 8 turns to stay within context window
        role = "User" if msg["role"] == "user" else "Assistant"
        lines.append(f"{role}: {msg['content']}")
    return "\n".join(lines)


# ── LLM-based country + topic extractor ──────────────────────────────────────

_COUNTRIES_BLOCK = "\n".join(f"  - {c}" for c in VALID_COUNTRIES)
_TOPICS_BLOCK    = "\n".join(f"  - {t}" for t in VALID_TOPICS)

EXTRACT_PROMPT = f"""\
You are a structured-data extractor.  Read the user's situation description and
extract two pieces of information:

1. COUNTRY — The single country the user is currently in or asking about.
   Match it to the closest entry in this exact list (lowercase, same spelling):
{_COUNTRIES_BLOCK}
   If no country can be identified, output null.

2. TOPICS — One or more topics from this exact list that best match what the user
   needs help with:
{_TOPICS_BLOCK}
   Choose all that clearly apply.  If nothing matches, output an empty list.

Respond ONLY with a JSON object on a single line, like this:
{{{{"country": "germany", "topics": ["legal_assistance", "asylum_procedure"]}}}}

No explanation, no markdown, no extra keys.  Use null for country if not found.

User description: {{situation}}
"""


EXTRACT_SYSTEM = (
    "You are a structured-data extractor. Output only valid JSON, no markdown, "
    "no explanation."
)


def extract_country_and_topics(situation: str) -> tuple[str | None, list[str]]:
    """
    Call Thaura to extract a normalised country and topic list from free text.
    Returns (country_or_None, topics_list).  Falls back to (None, []) on any error.
    """
    user_prompt = EXTRACT_PROMPT.format(situation=situation)
    raw = ""
    try:
        raw = call_infomaniak(
            system_prompt=EXTRACT_SYSTEM,
            user_prompt=user_prompt,
            max_tokens=256,
        ).strip()
        # Strip accidental markdown fences
        raw = raw.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(raw)
        country = parsed.get("country")
        # Validate country against known list
        if country and country.lower() not in VALID_COUNTRIES:
            country = None
        topics: list[str] = [
            t for t in parsed.get("topics", [])
            if t in VALID_TOPICS
        ]
        return country, topics
    except Exception as exc:
        print(f"[extract_country_and_topics] failed: {exc}  raw={raw!r}")
        return None, []


# ── FastAPI app ───────────────────────────────────────────────────────────────

app = FastAPI(title="Rights in Exile Chatbot", redirect_slashes=False)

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
    # Present when the first step is a button-choice step.
    button_labels: dict[str, str] | None = None


class IntakeRequest(BaseModel):
    session_id: str
    answer: str


class IntakeResponse(BaseModel):
    phase: str                        # "intake" | "rag"
    question: str | None = None       # next question (intake phase only)
    step: str | None = None
    # When the next step has button options, these are sent so the HTML can
    # render clickable chips instead of a free-text textarea.
    button_labels: dict[str, str] | None = None
    message: str | None = None        # transition message (when phase → rag)


class MessageRequest(BaseModel):
    session_id: str
    message: str


class MessageResponse(BaseModel):
    answer: str
    sources: list[str]


class AnalyticsSummary(BaseModel):
    total_sessions: int
    top_countries: dict[str, int]
    top_topics: dict[str, int]


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/session/start", response_model=StartResponse)
async def session_start():
    """Create a new session and return the first intake question."""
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
    """
    Reset an existing session back to intake phase.
    Convenience endpoint for the 'New Chat' button in the frontend.
    The client may also simply call /session/start to get a brand-new session.
    """
    session = get_session(body.session_id)
    session["phase"] = "intake"
    session["intake_step"] = 0
    session["user_role"] = None
    session["country"] = None
    session["topics"] = []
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
    """
    Receive user answer for the current intake step.
    Advances through intake steps; when all are done, transitions to RAG phase.
    """
    session = get_session(body.session_id)

    if session["phase"] != "intake":
        raise HTTPException(status_code=400, detail="Session is already in RAG phase. Use /session/message.")

    step_index = session["intake_step"]
    step = INTAKE_STEPS[step_index]
    answer = body.answer.strip()

    # Parse answer according to step type
    if step["id"] == "situation":
        # Free-text situation description → LLM extracts country + topics.
        # We do NOT store the raw text on the session.
        country, topics = extract_country_and_topics(answer)
        session["country"] = country
        session["topics"] = topics
        print(
            f"[{body.session_id[:8]}] extracted country={country!r} "
            f"topics={topics!r} from situation: {answer[:80]!r}"
        )

    elif step["type"] == "single_choice":
        # The HTML sends the slug directly (e.g. "refugee"), so look it up in
        # the options values.  Fall back to "researcher" as a safe default.
        answer_slug = answer.strip().lower()
        if answer_slug in step["options"]:
            # Key is already the slug (new format)
            session[step["field"]] = step["options"][answer_slug]
        elif answer_slug in step["options"].values():
            session[step["field"]] = answer_slug
        else:
            session[step["field"]] = "researcher"

    elif step["type"] == "free_text":
        # Generic free-text step (none currently, but kept for extensibility)
        session[step["field"]] = answer.lower() if answer else None

    elif step["type"] == "multi_choice":
        selected_keys = [k.strip() for k in answer.split(",")]
        selected_topics = [
            step["options"][k]
            for k in selected_keys
            if k in step["options"]
        ]
        if not selected_topics and answer:
            selected_topics = [answer.lower()]
        session[step["field"]] = selected_topics

    # Advance to next intake step
    session["intake_step"] = step_index + 1

    # Check if intake is complete
    if session["intake_step"] >= len(INTAKE_STEPS):
        session["phase"] = "rag"
        log_intake(
            session_id=body.session_id,
            user_role=session.get("user_role"),
            country=session.get("country"),
            topics=session.get("topics", []),
        )
        country_str = session.get("country") or "your location"
        raw_topics  = session.get("topics", [])
        # Pretty-print topic slugs for the transition message
        topic_labels = {
            "asylum_procedure":          "asylum procedure",
            "coi_country_of_origin":     "country of origin information",
            "detention":                 "detention",
            "family_reunification":      "family reunification",
            "healthcare":                "healthcare",
            "interpreters_and_translators": "interpreters & translators",
            "legal_assistance":          "legal assistance",
            "lgbtqi":                    "LGBTQI+ support",
            "mental_health":             "mental health",
            "organisations_directory":   "finding organisations",
            "regional_human_rights":     "regional human rights",
            "statelessness":             "statelessness",
            "unaccompanied_minors":      "unaccompanied minors",
            "work_and_education":        "work & education",
        }
        topics_str = (
            ", ".join(topic_labels.get(t, t) for t in raw_topics)
            or "general asylum support"
        )
        transition_msg = (
            f"I've matched your situation to resources on "
            f"**{topics_str}** in **{country_str}**. "
        )
        return IntakeResponse(phase="rag", message=transition_msg)

    # Return next intake question
    next_step = INTAKE_STEPS[session["intake_step"]]
    return IntakeResponse(
        phase="intake",
        question=next_step["question"],
        step=next_step["id"],
        button_labels=next_step.get("button_labels"),
    )


@app.post("/session/message", response_model=MessageResponse)
async def session_message(body: MessageRequest):
    """
    Multi-turn RAG endpoint. Requires completed intake phase.
    Appends messages to session history and returns contextualised answer.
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

    # Build retriever with session's intake filters
    retriever = build_retriever(
        country=session.get("country"),
        topics=session.get("topics", []),
    )

    # Rewrite user query for retrieval (but answer with original wording)
    rewritten = rewrite_query(user_message)
    print(f"[{body.session_id[:8]}] rewrite: '{user_message}' → '{rewritten}'")

    docs = retriever.invoke(rewritten)

    if not docs:
        answer = (
            "I could not find a relevant resource for this question. "
            "Please contact AsyLex directly for further assistance."
        )
        sources: list[str] = []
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
        sources = list({
            doc.metadata["url"]
            for doc in docs
            if "url" in doc.metadata
        })

    # Append to session history
    session["history"].append({"role": "user", "content": user_message})
    session["history"].append({"role": "assistant", "content": answer})

    return MessageResponse(answer=answer, sources=sources)




@app.post("/session/message/stream")
async def session_message_stream(body: MessageRequest):
    """
    Streaming variant of /session/message.
    Returns a text/event-stream (SSE) where each event is one of:
      data: {"type":"token","text":"..."}   – streamed LLM token
      data: {"type":"sources","urls":[...]} – source URLs, sent once at the end
      data: {"type":"done"}                 – signals end of stream
    The full answer is also appended to session history before the stream closes.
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

    # Retrieval (done synchronously before streaming begins)
    retriever = build_retriever(
        country=session.get("country"),
        topics=session.get("topics", []),
    )
    rewritten = rewrite_query(user_message)
    print(f"[{body.session_id[:8]}] stream rewrite: '{user_message}' → '{rewritten}'")
    docs = retriever.invoke(rewritten)

    if not docs:
        # No docs — stream the fallback message as a single token then close
        fallback = (
            "I could not find a relevant resource for this question. "
            "Please contact AsyLex directly for further assistance."
        )
        session["history"].append({"role": "user", "content": user_message})
        session["history"].append({"role": "assistant", "content": fallback})

        async def no_docs_stream():
            import json as _json
            yield f"data: {_json.dumps({'type': 'token', 'text': fallback})}\n\n"
            yield f"data: {_json.dumps({'type': 'sources', 'urls': []})}\n\n"
            yield f"data: {_json.dumps({'type': 'done'})}\n\n"

        return StreamingResponse(no_docs_stream(), media_type="text/event-stream")

    context = "\n\n".join(
        f"URL: {doc.metadata.get('url', '')}\n{doc.page_content}"
        for doc in docs
    )
    sources = list({
        doc.metadata["url"]
        for doc in docs
        if "url" in doc.metadata
    })
    history_str = format_history(session["history"])
    user_prompt = ANSWER_USER_TEMPLATE.format(
        context=context,
        history=history_str,
        question=user_message,
    )

    async def token_stream():
        import json as _json
        loop = asyncio.get_event_loop()

        # Thaura's REST API returns the full completion in one response.
        # We run it in a thread pool so we don't block the event loop, then
        # emit the answer as a single token event so the SSE contract the
        # frontend relies on is fully preserved.
        def _call() -> str:
            return call_infomaniak(
                system_prompt=ANSWER_SYSTEM,
                user_prompt=user_prompt,
            )

        answer = await loop.run_in_executor(None, _call)

        # Persist to session history
        session["history"].append({"role": "user", "content": user_message})
        session["history"].append({"role": "assistant", "content": answer})

        yield f"data: {_json.dumps({'type': 'token', 'text': answer})}\n\n"
        yield f"data: {_json.dumps({'type': 'sources', 'urls': sources})}\n\n"
        yield f"data: {_json.dumps({'type': 'done'})}\n\n"

    return StreamingResponse(token_stream(), media_type="text/event-stream")


@app.get("/analytics/summary", response_model=AnalyticsSummary)
async def analytics_summary():
    """Return aggregated counts of intake choices from intake_log.jsonl."""
    if not ANALYTICS_LOG.exists():
        return AnalyticsSummary(total_sessions=0, top_countries={}, top_topics={})

    country_counts: dict[str, int] = {}
    topic_counts: dict[str, int] = {}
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
            c = record.get("country")
            if c:
                country_counts[c] = country_counts.get(c, 0) + 1
            for t in record.get("topics", []):
                topic_counts[t] = topic_counts.get(t, 0) + 1

    # Sort descending
    top_countries = dict(sorted(country_counts.items(), key=lambda x: -x[1]))
    top_topics = dict(sorted(topic_counts.items(), key=lambda x: -x[1]))

    return AnalyticsSummary(
        total_sessions=total,
        top_countries=top_countries,
        top_topics=top_topics,
    )


@app.get("/health")
async def health():
    return {"status": "ok"}


print("AsyLex Assistant Ready.")

@app.on_event("startup")
async def _print_routes():
    """Print all registered routes at startup so you can confirm the server
    is running the correct file version."""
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
