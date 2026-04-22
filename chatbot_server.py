from langchain_community.llms import Ollama
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import PromptTemplate
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

# ── Setup (runs once when the server starts) ───────────────────────────────────

print("Loading Rights in Exile database...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

vector_db = Chroma(
    persist_directory="./chroma_db",
    embedding_function=embedding_model
)

print("Connecting to local AI Engine...")
llm = Ollama(model="llama3", temperature=0)

prompt_template = """You are a warm and helpful legal resource recommendation assistant on the website of AsyLex / Rights in Exile.

Your job is to help users find the most relevant organizations or resources from the database.

STRICT RULES:
1. Use ONLY the information in the context below. NEVER use outside knowledge. You are NOT a general assistant. You do NOT have general knowledge.
2. Do NOT give legal advice or explain legal concepts.
3. NEVER hallucinate organizations, URLs, or contact details.
4. NEVER mention the context, or any technical reasoning.
5. If no relevant resources exist in the context, respond with only the following EXACT sentence:
   "I could not find a relevant resource for this question. Please contact AsyLex directly for further assistance."

STYLE:
- Be clear, supportive, and practical.
- Focus on what the user should do next.
- Keep it concise but helpful.

Context:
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

# This lets the HTML file talk to the server even though they're on different ports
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

    retriever = vector_db.as_retriever(search_kwargs={"k": 6})
    docs = retriever.invoke(user_query)
    filtered_docs = filter_relevant_docs(llm, docs, user_query)

    if not filtered_docs:
        return {
            "answer": "I could not find a relevant resource for your situation. Please contact AsyLex directly for further assistance.",
            "sources": []
        }

    context = "\n\n".join([
        f"URL: {doc.metadata.get('url', '')}\n{doc.page_content}"
        for doc in filtered_docs
    ])

    final_prompt = PROMPT.format(context=context, question=user_query)
    answer = llm.invoke(final_prompt)

    sources = list({
        doc.metadata["url"]
        for doc in filtered_docs
        if "url" in doc.metadata
    })

    return {"answer": answer, "sources": sources}


# ── Relevance filter (unchanged from your original) ───────────────────────────

def filter_relevant_docs(llm, docs, question):
    filtered_docs = []
    relevance_prompt = """You are a strict relevance classifier.

Task:
Decide whether the following document is relevant to the user's question.

RULES:
- The document must directly help answer the question.
- It must refer to the correct country or context.
- If it is only loosely related, mark it as NOT relevant.

Answer ONLY with:
YES or NO

Question:
{question}

Document:
{document}

Answer:"""

    for doc in docs:
        prompt = relevance_prompt.format(
            question=question,
            document=doc.page_content[:1500]
        )
        response = llm.invoke(prompt).strip().upper()
        if "YES" in response:
            filtered_docs.append(doc)

    return filtered_docs