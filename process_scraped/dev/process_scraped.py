"""
process_scraped.py  —  Chunk, embed, and index scraped pages into Qdrant.

Changes vs. original:
  - Forwards the new `countries` and `topics` metadata fields from
    scraped_data.json into each chunk's metadata so Qdrant can filter on them.
  - Everything else (model, chunk size, BM25 pickle) is unchanged.
"""

import json
import pickle
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# 1. Load scraped JSON
print("Loading scraped_data.json...")
with open("scraped_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

documents = []
for item in data:
    doc = Document(
        page_content=item["content"],
        metadata={
            "title": item["title"],
            "url": item["url"],
            # NEW: tag arrays carried through from scraper
            "countries": item.get("countries", []),
            "topics": item.get("topics", []),
            "country_specific": item.get("country_specific", False),
        },
    )
    documents.append(doc)

print(f"Loaded {len(documents)} pages.")

# 2. Chunk
print("Splitting into chunks...")
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " "],
)
chunks = splitter.split_documents(documents)
print(f"Created {len(chunks)} chunks.")

# NOTE: LangChain's RecursiveCharacterTextSplitter inherits metadata from the
# parent document onto every child chunk, so countries/topics are automatically
# present on each chunk without any extra work.

# 3. Save chunks for BM25
print("Saving chunks.pkl for BM25 retriever...")
with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

# 4. Embedding model
print("Loading embedding model (BAAI/bge-base-en-v1.5)...")
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)

# 5. Build persistent Qdrant DB
print("Building Qdrant vector DB...")
client = QdrantClient(path="./qdrant_db")

sample_vector = embedding_model.embed_query("test")
dim = len(sample_vector)

# Delete existing collection if it exists, then recreate fresh
if client.collection_exists("rag_collection"):
    print("Dropping existing rag_collection...")
    client.delete_collection("rag_collection")

client.create_collection(
    collection_name="rag_collection",
    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
)

vector_db = QdrantVectorStore(
    client=client,
    collection_name="rag_collection",
    embedding=embedding_model,
)
vector_db.add_documents(chunks)

print("Done! qdrant_db/ and chunks.pkl written.")
