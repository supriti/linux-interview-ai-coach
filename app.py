import streamlit as st
import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore
import requests
import os
# REMOVED: from llama_index.core.query_engine import SimpleQueryEngine # This import is no longer needed/valid

# --- Ollama Connection Check ---
def check_ollama_status(model_name, host):
    try:
        # Check if the server is running
        response = requests.get(host, timeout=5)
        if response.status_code != 200:
             return f"Server is running but returned status {response.status_code}."
        
        # Check if the specific model is available (this is usually the failure point)
        tags_url = f"{host}/api/tags"
        tags_response = requests.get(tags_url, timeout=10).json()
        available_models = [m['name'] for m in tags_response.get('models', [])]
        
        if f"{model_name}:latest" not in available_models and model_name not in available_models:
             return f"Model '{model_name}' is not found on the server. Please run 'ollama pull {model_name}'."
        
        return "OK"
    except requests.exceptions.ConnectionError:
        return f"Connection Failed. Ollama server is not running at {host}. Please launch Ollama.app."
    except Exception as e:
        return f"Check failed due to unexpected error: {e}"

# --- Configuration ---
# You must ensure this model matches the one you pulled successfully: phi3:3.8b
OLLAMA_MODEL = "phi3:3.8b"
OLLAMA_HOST = "http://localhost:11434"

# Set model to the stable Phi-3 model with long timeout and explicit host
Settings.llm = Ollama(model=OLLAMA_MODEL, request_timeout=300.0, host=OLLAMA_HOST)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")
Settings.chunk_size = 1024 # Match ingest script

st.set_page_config(page_title="Linux Interview AI Coach", layout="wide")

st.title("👨‍💻 Linux Interview AI Coach (LIAIC)")
st.caption("Grounded answers on Linux internals using open-source RAG.")

# --- Initialization and Setup ---
if "query_engine" not in st.session_state:
    st.info("Initializing RAG Engine. Please wait...")
    
    # Check Ollama status before loading the index
    status = check_ollama_status(OLLAMA_MODEL, OLLAMA_HOST)
    if status != "OK":
        st.error(f"LLM Dependency Error: {status}")
        st.session_state.query_engine = None
    else:
        # Use st.cache_resource to ensure the index is only loaded once, even on reruns.
        @st.cache_resource
        def setup_rag_engine():
            DB_PATH = "./chroma_db"
            if not os.path.exists(DB_PATH):
                st.error(f"Database not found at {DB_PATH}. Please run 'python ingest_data.py' first.")
                return None
            
            try:
                # Re-initialize ChromaDB client and collection (must match ingest_data.py)
                chroma_client = chromadb.PersistentClient(path=DB_PATH)
                chroma_collection = chroma_client.get_or_create_collection("linux_internals_course")
                vector_store = ChromaVectorStore(chroma_collection=chroma_collection)
                
                # Load the existing index from the vector store
                index = VectorStoreIndex.from_vector_store(vector_store=vector_store)
                
                # Create a Query Engine with a custom prompt to force structured, cited answers
                system_prompt = (
                    "You are an expert Linux Internals tutor. Your task is to answer the user's question. "
                    "Gather information only from the provided context and present the answer as a structured, "
                    "concise course module with headings, bullet points, and a summary. "
                    "ALWAYS cite the source documents (file names) used at the end of the response."
                )
                
                return index.as_query_engine(
                    similarity_top_k=3,
                    system_prompt=system_prompt
                )
            except Exception as e:
                st.error(f"Failed to initialize RAG Engine. Error: {e}")
                return None

        st.session_state.query_engine = setup_rag_engine()
        
        if st.session_state.query_engine:
            st.session_state.messages = [{"role": "assistant", "content": "Welcome! Ask me a question about Linux internals or troubleshooting."}]

# --- Chat Interface Logic ---
if "messages" in st.session_state:
    # Display previous messages
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Handle new user input
    if prompt := st.chat_input("Ask a Linux internals or troubleshooting question..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            if st.session_state.query_engine:
                with st.spinner("Thinking... Retrieving context from Linux docs."):
                    # RAG query happens here
                    response = st.session_state.query_engine.query(prompt)
                    
                    response_text = response.response
                    source_nodes = [node.metadata.get('file_name', 'Unknown Source') for node in response.source_nodes]

                    if not response_text or response_text.strip() == "":
                        output = (
                            "**⚠️ Response Generation Failed (Generation Step).**\n\n"
                            "The Ollama model (Phi-3 3.8B) either timed out or returned an empty response. "
                            "Please check the following:\n"
                            "1. **Ollama Status:** Is the Ollama application running on your Mac?\n"
                            "2. **Check Logs:** Look for errors or timeouts in the Ollama terminal/logs.\n"
                            "3. **Retrieval Status (Dev Info):** The RAG successfully found context in these file(s): "
                            f"**{', '.join(set(source_nodes))}**."
                        )
                        st.markdown(output)
                        st.session_state.messages.append({"role": "assistant", "content": output})
                    else:
                        # Display the final, formatted response
                        st.markdown(response_text)
                        
                        # Display source context for transparency
                        st.caption(f"Sources Used: {', '.join(set(source_nodes))}")

                        st.session_state.messages.append({"role": "assistant", "content": response_text})
            else:
                st.markdown("Cannot process query. RAG Engine failed to initialize.")