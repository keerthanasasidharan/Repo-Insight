# RepoInsight AI - Codebase Q&A Platform

RepoInsight AI is an advanced, local Retrieval-Augmented Generation (RAG) platform that allows software engineers, architects, and developers to explore, search, and analyze codebase structure and architecture through a conversational interface.

Built using **Streamlit**, **LangChain**, **ChromaDB**, and **Google Gemini (embeddings-001 / gemini-1.5-flash)**, the application downloads any public GitHub repository, splits source files using language-aware parsers, indexes them into a local vector database, and answers queries while citing the source code files.

---

## 🚀 Key Features

*   **Language-Aware Ingestion**: Utilizes `RecursiveCharacterTextSplitter.from_language` to split code chunks structurally based on language grammars (e.g., Python, Javascript, TypeScript, Java, C++, Go, Rust, and Markdown).
*   **Vector Database**: Persists vector representations locally using `Chroma` and Google's high-performance `models/embedding-001`.
*   **Strict RAG Chat Persona**: Employs Gemini 1.5 Flash with custom system prompts that strictly constrain it to make statements grounded in the provided codebase context, reporting specific missing references if the query cannot be answered.
*   **Automated Source Citation**: Dynamically compiles and displays absolute file path references of code snippets retrieved and referenced by the LLM for every message.
*   **Modern Aesthetics**: Premium dark-mode UI with beautiful styling, gradients, and custom components.

---

## 🛠️ Architecture Stack

*   **Frontend & Layout**: Streamlit (with custom CSS injections)
*   **Orchestration Framework**: LangChain
*   **Document Loading**: LangChain Community `GitLoader`
*   **Vector Database**: `langchain-chroma` (Chroma)
*   **AI Engine**: `langchain-google-genai` (embeddings-001 & gemini-1.5-flash)

---

## 📋 Prerequisites

To run this application locally, you need:
1.  **Python 3.9+** installed on your system.
2.  **Git CLI** installed and added to your system's environment variable `PATH` (needed by `GitLoader` to clone repositories).
3.  A **Google Gemini API Key** (obtainable from [Google AI Studio](https://aistudio.google.com/)).

---

## 🔧 Installation & Usage Instructions

### 1. Set Up the Virtual Environment

Open your terminal in the workspace directory and execute:

```bash
# Create the virtual environment
python -m venv venv

# Activate it (Windows PowerShell)
.\venv\Scripts\activate

# Activate it (Linux / macOS)
source venv/bin/activate
```

### 2. Install Dependencies

Install the frozen required package versions:

```bash
pip install -r requirements.txt
```

### 3. Run the Streamlit Application

Start the local server by running:

```bash
streamlit run app.py
```

After starting, Streamlit will print the local URL (usually `http://localhost:8501`). Open this URL in your web browser.

---

## 🧭 How to Query Your Codebase

1.  **Enter your Google Gemini API Key** in the sidebar.
2.  **Input a public GitHub Repository URL** (e.g., `https://github.com/langchain-ai/langchain`).
3.  **Specify the branch** (default: `main`).
4.  **Click "Ingest & Index Codebase"**. The app will clone the repository, run structural chunking, build the local Chroma database, and notify you when complete.
5.  **Start Chatting!** Ask questions such as:
    *   *"What is the overall architecture of this repository?"*
    *   *"Find all functions that parse configuration files and explain how they work."*
    *   *"Is there a class dealing with API client credentials?"*
