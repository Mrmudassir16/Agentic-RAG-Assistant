# AI Knowledge Assistant (RAG + Agent)

A production-ready Retrieval-Augmented Generation (RAG) and Agentic search platform. This system allows you to upload documents (PDF, DOCX, TXT, MD), index them using FAISS and Sentence Transformers, and query them with a multi-turn chat assistant. 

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

- **Document Loading**: Robust loaders handling Word files (`.docx`), PDF pages (`.pdf`), text files (`.txt`), and Markdown (`.md`).
- **Local Dense Vectors**: Text is converted to dense vectors using `sentence-transformers/all-MiniLM-L6-v2` locally (no external cost or API key needed for embedding creation).
- **Double Persistence**: FAISS index is saved in binary format, and metadata records mapping chunks to files and page indices are kept in a separate clean JSON database on disk.
- **ReAct Agent Execution**: Integrates tools dynamically to solve complex, multi-step queries (document searches, internet fetches, calculator evaluations).
- **Session Memory**: In-memory session trackers support natural multi-turn conversations contextually.
- **Interactive UI**: Dark glassmorphic workspace featuring drag-and-drop triggers, thinking state loops, dynamic citation markers, and a document text inspector tray.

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
- A Gemini API Key from [Google AI Studio](https://aistudio.google.com/).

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

4. **Configure your API Key**:
   Open the `.env` file in the root directory and write your Gemini key:
   ```env
   GEMINI_API_KEY=your_actual_gemini_api_key_here
   ```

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
