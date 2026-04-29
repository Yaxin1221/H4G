import json
import pickle
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings   # CHANGED: langchain_community → langchain_huggingface (avoids deprecation warning)
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

# 1. Load scraped JSON data
print("Loading data...")
with open("scraped_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

documents = []
for item in data:
    doc = Document(
        page_content=item["content"],
        metadata={"title": item["title"], "url": item["url"]}
    )
    documents.append(doc)

# 2. Chunk the text
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=100,
    separators=["\n\n", "\n", ".", " "]
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} total chunks.")

# CHANGED: Save chunks to disk as chunks.pkl
# The chatbot needs these to build its BM25 (keyword) retriever at startup.
# BM25Retriever works on raw Document objects, not on a vector DB, so we
# must persist the chunks separately.
print("Saving chunks for BM25 retrieval...")
with open("chunks.pkl", "wb") as f:
    pickle.dump(chunks, f)

# 3. Embedding model
print("Downloading embedding model...")
# Kept BAAI/bge-base-en-v1.5 — stronger than all-MiniLM-L6-v2 for retrieval tasks.
# normalize_embeddings=True ensures cosine similarity works correctly.
embedding_model = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    encode_kwargs={"normalize_embeddings": True}
)

# 4. Create persistent Qdrant vector database
# CHANGED: Use QdrantClient(path=...) instead of QdrantClient(":memory:")
# so the chatbot server can load the DB without re-indexing every restart.
# CHANGED: Build the store via constructor + add_documents instead of from_documents()
# from_documents() tries to pass the client object as a kwarg into QdrantClient.__init__,
# which causes:  TypeError: Client.__init__() got an unexpected keyword argument 'client'
print("Creating Qdrant vector database (persistent)...")
client = QdrantClient(path="./qdrant_db")

sample_vector = embedding_model.embed_query("test")
dim = len(sample_vector)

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

print("Done! Database saved to './qdrant_db', chunks saved to 'chunks.pkl'.")