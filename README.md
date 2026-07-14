# AI Knowledge Hub (Agentic RAG Assistant)

A production-ready, hybrid Retrieval-Augmented Generation (RAG) and Agentic search platform. This system allows you to upload documents (PDF, DOCX, TXT, MD), index them using a hybrid dense-sparse search index (FAISS + BM25 with Reciprocal Rank Fusion), and query them using state-of-the-art LLM providers (Gemini, Groq, OpenRouter, or local offline Ollama) via a multi-turn conversational UI.

The application features a dual execution mode:
1. **Doc RAG**: Strict retrieval-augmented answers compiled entirely from uploaded documents.
2. **ReAct Agent**: A LangChain-driven agent capable of orchestrating Document Search, Web Search (DuckDuckGo), and safe mathematical operations depending on query needs.

---

## Architecture Diagram

The system architecture flows as follows:

```mermaid
flowchart TD
    subgraph Data Injection
        A[Upload PDF/DOCX/TXT/MD] --> B[load_document parsing]
        B --> C[split_documents chunking]
        C --> D[HuggingFace Embeddings]
        D --> E[(FAISS Vector Database)]
        C --> F[(JSON Metadata Storage)]
    end

    subgraph Chat Execution
        G[User Query] --> H{Mode Controller}
        
        H -->|RAG Mode| I[RAG Chain]
        I --> J[Search FAISS Vector DB]
        J --> K[Format Context Prompts]
        K --> L[Invoke Gemini API]
        
        H -->|Agent Mode| M[LangChain ReAct Agent]
        M --> N[Retrieve Action Details]
        N -->|Document Search| O[Query FAISS Vector DB]
        N -->|Web Search| P[Query DuckDuckGo API]
        N -->|Calculator| Q[Safe Numeric Evaluation]
        O & P & Q --> R[Gemini Reasoning Iteration]
        R -->|Loop| M
    end

    L --> S[Send Answer & Citations to UI]
    R --> S
```

---

## Features

- **Multi-LLM Provider Engine**: Fully integrated with Google Gemini, Groq, OpenRouter, and local offline Ollama models.
- **Hybrid Search Retrieval**: Combines FAISS (dense semantic vectors) and rank-BM25 (sparse keyword matching) using Reciprocal Rank Fusion (RRF) for highly accurate search context.
- **Flexible Embeddings**: Supports Google GenAI Embeddings, local Ollama Embeddings, or local offline CPU HuggingFace Embeddings (`all-MiniLM-L6-v2`) as a cost-free fallback.
- **Document Parsing**: Robust loaders handling Word files (`.docx`), PDF pages (`.pdf`), text files (`.txt`), and Markdown (`.md`).
- **Double Persistence**: FAISS vector database index and document-level metadata records are persisted on disk.
- **ReAct Agent Execution**: Integrates tools dynamically to solve complex, multi-step queries (document searches, internet searches, and safe calculator evaluations).
- **Session Memory**: In-memory session trackers support natural multi-turn conversations.
- **Interactive Premium UI**: Dark glassmorphic workspace featuring drag-and-drop file uploads, LLM configuration panels, real-time agent thinking trace steps, dynamic citation references, and a document text inspector tray.

---

## API Documentation

### 1. Serves UI Home
- **Method**: `GET /`
- **Response**: The frontend SPA page.

### 2. System Status
- **Method**: `GET /health`
- **Response**:
  ```json
  {
    "status": "healthy",
    "vector_store_initialized": true,
    "uploads_count": 3
  }
  ```

### 3. Upload Files
- **Method**: `POST /upload`
- **Request Type**: `multipart/form-data`
- **Form-data Parameter**: `files` (List of uploaded files)
- **Response**:
  ```json
  {
    "message": "Successfully processed 2 file(s).",
    "processed_files": ["quarterly_report.pdf", "user_guide.md"]
  }
  ```

### 4. Chat Dialogues
- **Method**: `POST /chat`
- **Request JSON**:
  ```json
  {
    "message": "What was the revenue in Q3 2025 according to the report?",
    "session_id": "session_a8b9c10",
    "mode": "agent"
  }
  ```
- **Response JSON**:
  ```json
  {
    "answer": "According to the quarterly report [Source 1], the revenue in Q3 2025 was $4.2M.",
    "citations": [
      {
        "ref_id": 1,
        "file_name": "quarterly_report.pdf",
        "page_number": 3,
        "chunk_text": "The company posted a record Q3 2025 revenue of $4.2M, showing robust growth..."
      }
    ],
    "session_id": "session_a8b9c10"
  }
  ```

### 5. Clear Database
- **Method**: `POST /clear`
- **Response**:
  ```json
  {
    "status": "success",
    "message": "Knowledge base index and chat history cleared successfully."
  }
  ```

---

## Local Setup Instructions

### Prerequisites
- Python 3.10 or 3.11 installed.
- A Gemini API Key from [Google AI Studio](https://aistudio.google.com/) (or keys for Groq/OpenRouter, or local Ollama setup).

### Installation Steps

1. **Clone or copy the project files** into a directory:
   ```bash
   cd "Agentic RAG Assistant"
   ```

2. **Create a virtual environment** and activate it:
   ```bash
   python -m venv venv
   # On Windows:
   .\venv\Scripts\activate
   # On Mac/Linux:
   source venv/bin/activate
   ```

3. **Install the dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Configure your Environment Variables**:
   Open the `.env` file in the root directory and configure the API keys for the providers you plan to use:
   ```env
   GEMINI_API_KEY=your_gemini_api_key
   GROQ_API_KEY=your_groq_api_key
   OPENROUTER_API_KEY=your_openrouter_api_key
   ```
   *Note: If you run Ollama locally or fall back to local HuggingFace embeddings, you do not need online API keys.*

5. **Start the local server**:
   ```bash
   python app.py
   ```
   The application will start in reload mode at `http://localhost:10000`.

---

## Deployment on Render

This project is fully ready for deployment on **Render** (via web service).

1. **Create a Render Account** and connect your Github repository.
2. Select **New Web Service**.
3. Render will automatically detect the settings if you use `render.yaml` configuration or you can configure them manually:
   - **Environment**: `Python`
   - **Build Command**: `pip install -r requirements.txt`
   - **Start Command**: `uvicorn app:app --host 0.0.0.0 --port $PORT`
4. **Environment Variables**:
   Add `GEMINI_API_KEY` under the Environment section on the Render dashboard with your Google AI Studio API key.
5. Click **Deploy Web Service**.
