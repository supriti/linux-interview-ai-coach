# 👨‍💻 Linux Interview AI Coach (LIAIC)



This project creates a custom, grounded AI tutor designed to answer complex Linux internals and troubleshooting questions using **only** authoritative documentation (like the CS 341 coursebook). It eliminates the problem of scattered resources by building a single, searchable knowledge base using **Retrieval-Augmented Generation (RAG)**.

The entire application runs locally using open-source tools (Ollama, HuggingFace, LlamaIndex).

## 💡 AI Architecture Overview

| Layer | Component | Function |
| :--- | :--- | :--- |
| **Data Source** | Local Files (`./data`) | Your authoritative documentation (e.g., PDF, MD, TXT files). |
| **Embedding** | `BAAI/bge-small-en-v1.5` | Converts text into numerical vectors for searching. |
| **Vector DB** | ChromaDB | Stores the vectors (the knowledge base index). |
| **LLM/Generator** | Ollama (`gemma:2b`) & LlamaIndex | Generates structured, cited, course-like answers based *only* on retrieved context. |
| **Interface** | Streamlit (`app.py`) | The user-friendly chat interface. |

## 🚀 One-Page Setup and Execution Guide

Follow these steps sequentially to launch the Linux AI Coach on macOS.

### Prerequisites

1.  **Python 3.10+**: Must be installed and functioning (e.g., via Homebrew).
2.  **Ollama**: The desktop application must be downloaded, installed, and **running** in your macOS menu bar.

### Step 1: Clone and Prepare the Environment

Open your terminal and execute these commands:

```bash
# Clone the repository
# git clone <YOUR_REPO_URL>
# cd <PROJECT_FOLDER>

# Create and activate a modern Python virtual environment
python3 -m venv venv_311
source venv_311/bin/activate

# Install all required dependencies
pip install -r requirements.txt

# Pull the required local language model
ollama pull gemma:2b

# Create the data folder
mkdir data

# ⚠️ ACTION: Place your Linux documentation (PDFs/MD files) into the ./data folder.
Step 2: Build the Knowledge Base (Indexing)
Run the ingestion script. This process converts your documents into a searchable vector index (chroma_db).

Bash

python3 ingest_data.py
(Wait for the ✅ FINAL SUCCESS message. This may take several minutes depending on the size of your data.)

Step 3: Launch the AI Coach
Once indexing is complete, start the Streamlit application:

Bash

streamlit run app.py
The application will open in your web browser. 
You can now ask complex questions like: "Explain the memory management components of the Linux kernel and their purpose," 
and the AI will respond using the context from your provided documentation.