import streamlit as st
import chromadb
from llama_index.core import Settings, VectorStoreIndex
from llama_index.llms.ollama import Ollama
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.chroma import ChromaVectorStore

# Configure the same settings used for ingestion
# NOTE: The Ollama server must be running and the 'mistral' model must be pulled.
Settings.llm = Ollama(model="mistral", request_timeout=120.0)
Settings.embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-small-en-v1.5")

st.set_page_config(page_title="Linux Interview AI Coach", layout="wide")

st.title("👨‍💻 Linux Interview AI Coach (LIAIC)")
st.caption("Grounded answers on Linux internals using open-source RAG.")

# --- Initialization and Setup ---
# This block runs only once when the app starts, loading the persistent index.
if "query_engine" not in st.session_state:
    st.info("Initializing RAG Engine. Please wait...")
    
    # Use st.cache_resource to ensure the index is only loaded once, even on reruns.
    @st.cache_resource
    def setup_rag_engine():
        try:
            # Re-initialize ChromaDB client and collection (must match ingest_data.py)
            chroma_client = chromadb.PersistentClient(path="./chroma_db")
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
            st.error(f"Failed to initialize RAG Engine. Did you run 'python ingest_data.py' first? Error: {e}")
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
                            "The Ollama model (Mistral) either timed out or returned an empty response. "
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