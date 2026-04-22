import json
from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# 1. Load your scraped JSON data
print("Loading data...")
with open("scraped_data.json", "r", encoding="utf-8") as f:
    data = json.load(f)

# Convert the JSON dictionaries into LangChain "Document" objects
documents = []
for item in data:
    # We store the URL and title in 'metadata' so the chatbot can cite its sources later!
    doc = Document(
        page_content=item["content"], 
        metadata={"title": item["title"], "url": item["url"]}
    )
    documents.append(doc)

# 2. Chunk the text
print("Splitting text into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,    # Max characters per chunk
    chunk_overlap=200,  # 200 character overlap to keep context intact
    separators=["\n\n", "\n", ".", " "] # Tries to split at paragraphs first, then sentences
)
chunks = text_splitter.split_documents(documents)
print(f"Created {len(chunks)} total chunks.")

# 3. Choose an Embedding Model
# We are using a free, local, open-source model from HuggingFace
print("Downloading embedding model (this might take a moment the first time)...")
embedding_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# 4. Create and save the Vector Database
print("Creating Chroma vector database...")
vector_db = Chroma.from_documents(
    documents=chunks, 
    embedding=embedding_model, 
    persist_directory="./chroma_db" # Saves the database to a folder on your computer
)

print("Done! Your RAG database is ready in the './chroma_db' folder.")