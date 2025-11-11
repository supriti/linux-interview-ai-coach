import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import SimpleDirectoryReader
import os
import time

print("--- Linux Interview AI Coach (LIAIC) Ingestion Script ---")
print("Starting RAG Indexing Process...")

# --- 1. Configuration Settings ---
print("\n[STEP 1/4] Configuring LLM and Embedding Models...")

# Note: Ensure the Ollama server (Ollama.app) is running on your Mac.
# FINAL CORRECTED MODEL: Switched to phi3:3.8b for stability and availability.
OLLAMA_MODEL = "phi3:3.8b"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 1024

try:
    # Set the LLM to use the Phi-3 model
    Settings.llm = Ollama(model=OLLAMA_MODEL, request_timeout=300.0)
    print(f"   -> LLM set to Ollama Model: {OLLAMA_MODEL} (Timeout: 300s)")
except Exception as e:
    print(f"   ❌ FATAL ERROR: Could not connect to Ollama server or find model '{OLLAMA_MODEL}'.")
    print(f"      Please ensure Ollama.app is running and you have run 'ollama pull {OLLAMA_MODEL}'.")
    exit()

try:
    # Use a high-quality open-source embedding model
    Settings.embed_model = HuggingFaceEmbedding(model_name=EMBEDDING_MODEL)
    print(f"   -> Embedding Model set to Hugging Face: {EMBEDDING_MODEL}")
except Exception as e:
    print(f"   ❌ FATAL ERROR: Could not load HuggingFaceEmbedding model '{EMBEDDING_MODEL}'.")
    print("      Check internet connection or ensure necessary libraries are installed.")
    exit()

Settings.chunk_size = CHUNK_SIZE
print(f"   -> Document Chunk Size set to: {CHUNK_SIZE} tokens")

# --- 2. Load Documents ---
print("\n[STEP 2/4] Loading Source Documents...")
DATA_DIR = "./data"
if not os.path.exists(DATA_DIR):
    print(f"   ❌ ERROR: Source directory '{DATA_DIR}' not found.")
    print("      Action required: Create a folder named 'data' and place your Linux documentation inside.")
    exit()

print(f"   -> Reading files from directory: {DATA_DIR}")
start_time = time.time()
try:
    # This reads all supported files (PDF, TXT, MD, etc.) from the 'data' folder
    documents = SimpleDirectoryReader(DATA_DIR).load_data()
    load_time = time.time() - start_time
    
    if not documents:
        print("   ⚠️ WARNING: No documents found or loaded in './data'. The index will be empty.")
    else:
        print(f"   ✅ Successfully loaded {len(documents)} document(s) in {load_time:.2f} seconds.")

except Exception as e:
    print(f"   ❌ ERROR loading documents: {e}")
    exit()

# --- 3. Setup ChromaDB Client and Collection ---
print("\n[STEP 3/4] Initializing Chroma Vector Database...")
DB_PATH = "./chroma_db"
COLLECTION_NAME = "linux_internals_course"

try:
    print(f"   -> Using persistent storage path: {DB_PATH}")
    chroma_client = chromadb.PersistentClient(path=DB_PATH) # Stores data on disk
    
    print(f"   -> Getting or creating collection: {COLLECTION_NAME}")
    chroma_collection = chroma_client.get_or_create_collection(COLLECTION_NAME)
    vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
    
    print("   ✅ ChromaDB client and vector store initialized.")
except Exception as e:
    print(f"   ❌ FATAL ERROR: Could not initialize ChromaDB. Error: {e}")
    exit()

# --- 4. Build the RAG Index (Chunk, Embed, and Store) ---
print(f"\n[STEP 4/4] Building RAG Index and generating embeddings...")
start_index_time = time.time()
try:
    # This is the core RAG step: chunking documents, embedding them, and writing to ChromaDB.
    index = VectorStoreIndex.from_documents(
        documents,
        vector_store=vector_store,
        show_progress=True # Show progress bar during chunking/embedding
    )
    total_index_time = time.time() - start_index_time
    
    print("\n------------------------------------------------------------")
    print(f"✅ FINAL SUCCESS: Index built and data ingested!")
    print(f"Total indexing time: {total_index_time:.2f} seconds.")
    print(f"Knowledge Base saved to disk at: {DB_PATH}/{COLLECTION_NAME}")
    print("You can now run 'streamlit run app.py' to start the AI Coach.")
    print("------------------------------------------------------------")

except Exception as e:
    print(f"\n❌ FATAL ERROR: An error occurred during indexing (embedding or storing). Error: {e}")