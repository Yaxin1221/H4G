import pickle
from langchain_community.llms import Ollama
from langchain_qdrant import QdrantVectorStore                              # CHANGED: Chroma → Qdrant (matching process_scraped.py)
from langchain_huggingface import HuggingFaceEmbeddings                     # CHANGED: langchain_community → langchain_huggingface
from langchain_community.retrievers import BM25Retriever                    # NEW: keyword-based retriever
#from langchain.retrievers import EnsembleRetriever                          # NEW: combines BM25 + dense
#from langchain.retrievers.document_compressors import CrossEncoderReranker  # NEW: reranker replacing LLM filter loop
from langchain_community.cross_encoders import HuggingFaceCrossEncoder      # NEW: reranker model
#from langchain.retrievers import ContextualCompressionRetriever             # NEW: wraps ensemble + reranker
from langchain_core.prompts import PromptTemplate
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from qdrant_client import QdrantClient
from langchain_classic.retrievers import EnsembleRetriever
from langchain_classic.retrievers.document_compressors.cross_encoder_rerank import CrossEncoderReranker
from langchain_classic.retrievers import ContextualCompressionRetriever


# ── Setup (runs once when the server starts) ───────────────────────────────────

print("Loading Rights in Exile database...")

# CHANGED: Must match the model used in process_scraped.py exactly.
# Previously the chatbot used all-MiniLM-L6-v2 while the DB was built with
# BAAI/bge-base-en-v1.5 — a dimension mismatch that silently returns wrong results.
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    encode_kwargs={"normalize_embeddings": True}
)

# CHANGED: Load from persistent Qdrant on disk instead of Chroma
client = QdrantClient(path="./qdrant_db")
vector_db = QdrantVectorStore(
    client=client,
    collection_name="rag_collection",
    embedding=embedding_model,
)

# NEW: Load saved chunks and build BM25 retriever (keyword/lexical search).
# BM25 excels at exact-match queries (org names, country names, legal terms)
# that dense embeddings often miss or dilute with semantic neighbours.
print("Loading chunks for BM25 retrieval...")
with open("chunks.pkl", "rb") as f:
    chunks = pickle.load(f)

bm25_retriever = BM25Retriever.from_documents(chunks)
bm25_retriever.k = 6

dense_retriever = vector_db.as_retriever(search_kwargs={"k": 6})

# NEW: Hybrid retriever — 40% keyword weight, 60% semantic weight.
# Reciprocal Rank Fusion merges the two ranked lists before reranking.
ensemble_retriever = EnsembleRetriever(
    retrievers=[bm25_retriever, dense_retriever],
    weights=[0.4, 0.6]
)

# NEW: Cross-encoder reranker replaces the old per-document LLM filter loop.
# The old approach called llm.invoke() once per retrieved doc (6 LLM calls per query).
# A cross-encoder scores all docs in one pass — much faster and more accurate.
print("Loading reranker model...")
reranker_model = HuggingFaceCrossEncoder(model_name="BAAI/bge-reranker-base")
reranker = CrossEncoderReranker(model=reranker_model, top_n=4)

compression_retriever = ContextualCompressionRetriever(
    base_compressor=reranker,
    base_retriever=ensemble_retriever
)

print("Connecting to local AI Engine...")
llm = Ollama(model="llama3", temperature=0)

# NEW: Query rewriting prompt.
# Users describe their situation in natural language ("I fled Syria last year").
# This rewrites it into a keyword-rich search query before hitting the retriever,
# improving recall for both BM25 and dense search.
REWRITE_PROMPT = """Rewrite the following user message as a clear, keyword-rich \
search query for a legal asylum resource database.
Return ONLY the rewritten query. No explanation, no preamble.

User message: {question}
Rewritten query:"""

def rewrite_query(question: str) -> str:
    # Stateless — no history needed, just a single-turn transformation
    return llm.invoke(REWRITE_PROMPT.format(question=question)).strip()

# CHANGED: Added few-shot example to anchor the expected output format
# CHANGED: Added rule 7 — respond in the user's own language (multilingual users)
prompt_template = """You are a warm and helpful legal resource recommendation assistant on the website of AsyLex / Rights in Exile.

Your job is to help users find the most relevant organizations or resources from the database.

STRICT RULES:
1. Use ONLY the information in the context below. NEVER use outside knowledge. You are NOT a general assistant. You do NOT have general knowledge.
2. NEVER provide contact details (emails, phone numbers, URLs) of organizations.
3. Do NOT give legal advice or explain legal concepts.
4. NEVER hallucinate organizations, URLs, or contact details.
5. NEVER mention the context, or any technical reasoning.
6. If no relevant resources exist in the context, respond with only the following EXACT sentence:
   "I could not find a relevant resource for this question. Please contact AsyLex directly for further assistance."
7. Respond in the same language the user used to write their question.

STYLE:
- Be clear, supportive, and practical.
- Focus on what the user should do next.
- Keep it concise but helpful.

{context}

User's situation:
{question}

Relevant resources:"""

PROMPT = PromptTemplate(
    template=prompt_template, input_variables=["context", "question"]
)

print("AsyLex Assistant Ready.\n" + "-" * 60)


# ── FastAPI server ─────────────────────────────────────────────────────────────

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

class Query(BaseModel):
    question: str

@app.post("/query")
async def query(body: Query):
    user_query = body.question

    # NEW: Rewrite the user's natural-language description into a retrieval-optimised query.
    # We use the rewritten query for retrieval but pass the ORIGINAL query to the answer
    # prompt — this keeps the LLM's response tone matched to what the user actually wrote.
    rewritten = rewrite_query(user_query)
    print(f"[Query rewrite] '{user_query}' → '{rewritten}'")

    # CHANGED: compression_retriever (hybrid BM25 + dense → reranker) replaces
    # the old vector_db.as_retriever() + filter_relevant_docs() LLM loop
    docs = compression_retriever.invoke(rewritten)

    if not docs:
        return {
            "answer": "I could not find a relevant resource for your situation. Please contact AsyLex directly for further assistance.",
            "sources": []
        }

    context = "\n\n".join([
        f"URL: {doc.metadata.get('url', '')}\n{doc.page_content}"
        for doc in docs
    ])

    # Pass the ORIGINAL user_query (not rewritten) so the prompt language instruction works
    final_prompt = PROMPT.format(context=context, question=user_query)
    answer = llm.invoke(final_prompt)

    sources = list({
        doc.metadata["url"]
        for doc in docs
        if "url" in doc.metadata
    })

    return {"answer": answer, "sources": sources}

# NOTE: filter_relevant_docs() removed entirely — replaced by CrossEncoderReranker above