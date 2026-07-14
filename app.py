import os
import logging
import uuid
import requests
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.responses import FileResponse, JSONResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

# Import services
from services.document_loader import load_document
from services.chunker import split_documents
from services.retriever import index_documents, clear_index, get_vector_store, load_documents_metadata, delete_document
from services.rag_chain import generate_rag_response
from services.agent import run_agent

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Directory names (configurable via environment variables for cloud persistence) - reloaded with keys
UPLOADS_DIR = os.getenv("UPLOADS_DIR", "uploads")
VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "vector_store")
DATA_DIR = os.getenv("DATA_DIR", "data")

app = FastAPI(title="AI Knowledge Assistant (RAG + ReAct)", version="2.0.0")

# Startup initialization
@app.on_event("startup")
def startup():
    logger.info("Initializing directories...")
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    os.makedirs(DATA_DIR, exist_ok=True)
    logger.info("Directories initialized successfully.")

# Mount static files
os.makedirs("static", exist_ok=True)
app.mount("/static", StaticFiles(directory="static"), name="static")

# In-Memory Session Store
# Structure: { session_id: [ {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."} ] }
chat_sessions: Dict[str, List[Dict[str, str]]] = {}

# --- Helper to determine embedding provider ---
def get_active_embedding_provider() -> str:
    """Returns 'google' if GEMINI_API_KEY is available, else 'huggingface'."""
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key and gemini_key.strip() != "":
        return "google"
    return "huggingface"

# --- Pydantic Models ---
class ChatRequest(BaseModel):
    message: str = Field(..., description="The user query or chat message.")
    session_id: str = Field(..., description="Unique ID for conversation thread tracking.")
    mode: str = Field("agent", description="Execution mode: 'rag' or 'agent'.")
    provider: str = Field("gemini", description="LLM Provider: 'gemini', 'groq', 'openrouter', or 'ollama'.")
    model: str = Field("gemini-2.5-flash", description="Model identifier name.")

class Citation(BaseModel):
    ref_id: int
    file_name: str
    page_number: int
    chunk_text: str

class IntermediateStep(BaseModel):
    thought: str
    tool: str
    tool_input: str
    observation: str

class ChatResponse(BaseModel):
    answer: str
    citations: List[Citation]
    session_id: str
    intermediate_steps: List[IntermediateStep] = []

# --- Endpoints ---

@app.get("/")
def get_index():
    """Serves the frontend application homepage."""
    index_path = os.path.join("templates", "index.html")
    if not os.path.exists(index_path):
        logger.error("index.html not found in templates directory.")
        return HTMLResponse("index.html template missing", status_code=404)
    return FileResponse(index_path)

@app.get("/health")
def health_check():
    """Health check endpoint."""
    index_exists = os.path.exists(os.path.join(VECTOR_STORE_DIR, "faiss", "index.faiss"))
    return {
        "status": "healthy",
        "vector_store_initialized": index_exists,
        "uploads_count": len(os.listdir(UPLOADS_DIR)) if os.path.exists(UPLOADS_DIR) else 0,
        "embedding_provider": get_active_embedding_provider()
    }

# --- Ollama Local Model List Fetch ---
@app.get("/ollama/models")
def get_ollama_models():
    """Fetches local models installed in Ollama via its tags API."""
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=3)
        if response.status_code == 200:
            data = response.json()
            models_list = [model["name"] for model in data.get("models", [])]
            return {"status": "success", "models": models_list}
    except Exception as e:
        logger.warning(f"Ollama local service unreachable: {str(e)}")
    return {"status": "offline", "models": [], "message": "Ollama local service is not running on http://localhost:11434"}

# --- Document Manager Endpoints ---
@app.get("/documents")
def get_documents():
    """Returns list of indexed documents and their stats."""
    return load_documents_metadata()

@app.delete("/documents/{file_name}")
def remove_document(file_name: str):
    """Deletes all vector chunks and BM25 entries for a specific document."""
    embed_provider = get_active_embedding_provider()
    success = delete_document(file_name, embed_provider)
    if success:
        return {"status": "success", "message": f"Document '{file_name}' deleted successfully."}
    else:
        raise HTTPException(status_code=404, detail=f"Document '{file_name}' not found.")

# --- Chat Sessions Endpoints ---
@app.get("/sessions")
def get_sessions():
    """Returns list of active conversation threads."""
    return list(chat_sessions.keys())

@app.get("/sessions/{session_id}")
def get_session_history(session_id: str):
    """Returns the chat message logs for a session."""
    if session_id in chat_sessions:
        return chat_sessions[session_id]
    raise HTTPException(status_code=404, detail="Session not found.")

@app.post("/sessions")
def create_session():
    """Creates a new conversation session."""
    new_id = "session_" + str(uuid.uuid4().hex)[:12]
    chat_sessions[new_id] = []
    return {"status": "success", "session_id": new_id}

@app.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    """Deletes a conversation session history."""
    if session_id in chat_sessions:
        del chat_sessions[session_id]
        return {"status": "success", "message": f"Session {session_id} deleted."}
    raise HTTPException(status_code=404, detail="Session not found.")

# --- Upload files ---
@app.post("/upload")
async def upload_files(files: List[UploadFile] = File(...)):
    """
    Accepts files, processes text extraction, chunks them,
    and indexes them in FAISS (dense vector) and BM25 (sparse keyword).
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files provided.")

    processed_files = []
    failed_files = []
    all_chunks = []

    for file in files:
        if not file.filename:
            continue
        
        ext = os.path.splitext(file.filename)[1].lower()
        if ext not in [".pdf", ".docx", ".txt", ".md"]:
            failed_files.append((file.filename, "Unsupported file format. Only PDF, DOCX, TXT, and MD are supported."))
            continue

        file_path = os.path.join(UPLOADS_DIR, file.filename)
        
        try:
            content = await file.read()
            with open(file_path, "wb") as buffer:
                buffer.write(content)
            
            # Load and parse
            docs = load_document(file_path)
            if not docs:
                failed_files.append((file.filename, "Document empty or could not extract text."))
                continue
                
            # Split
            chunks = split_documents(docs)
            all_chunks.extend(chunks)
            processed_files.append(file.filename)
            logger.info(f"Parsed file: {file.filename} with {len(chunks)} chunks.")
            
        except Exception as e:
            logger.error(f"Failed to process file {file.filename}: {str(e)}", exc_info=True)
            failed_files.append((file.filename, str(e)))

    if all_chunks:
        try:
            embed_provider = get_active_embedding_provider()
            index_documents(all_chunks, embed_provider)
            logger.info(f"Successfully indexed {len(all_chunks)} chunks.")
        except Exception as e:
            logger.error(f"Hybrid indexing failed: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Index storage failed: {str(e)}")

    response_payload = {
        "message": f"Successfully processed {len(processed_files)} file(s).",
        "processed_files": processed_files
    }
    if failed_files:
        response_payload["failed_files"] = [{"file_name": f[0], "reason": f[1]} for f in failed_files]
        
    return response_payload

# --- Chat Endpoint ---
@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    Executes RAG or ReAct Agent with the selected LLM provider and model.
    Captures conversation memory and intermediate thoughts trace.
    """
    session_id = request.session_id
    if session_id not in chat_sessions:
        chat_sessions[session_id] = []
        
    session_history = chat_sessions[session_id]
    embed_provider = get_active_embedding_provider()
    
    logger.info(f"Chat request - session: {session_id}, provider: {request.provider}, model: {request.model}, mode: {request.mode}")
    
    try:
        if request.mode == "rag":
            result = generate_rag_response(
                query=request.message,
                provider=request.provider,
                model=request.model,
                chat_history=session_history,
                embedding_provider=embed_provider
            )
            intermediate_steps = []
        elif request.mode == "agent":
            result = run_agent(
                query=request.message,
                provider=request.provider,
                model=request.model,
                chat_history=session_history,
                embedding_provider=embed_provider
            )
            intermediate_steps = result.get("intermediate_steps", [])
        else:
            raise HTTPException(status_code=400, detail="Invalid mode. Must be 'rag' or 'agent'.")
            
        # Append message history
        session_history.append({"role": "user", "content": request.message})
        session_history.append({"role": "assistant", "content": result["answer"]})
        
        # Enforce history length limit
        if len(session_history) > 20:
            chat_sessions[session_id] = session_history[-20:]
            
        return ChatResponse(
            answer=result["answer"],
            citations=[Citation(**cit) for cit in result["citations"]],
            session_id=session_id,
            intermediate_steps=[IntermediateStep(**step) for step in intermediate_steps]
        )
        
    except ValueError as val_err:
        logger.error(f"Configuration or validation error: {str(val_err)}")
        raise HTTPException(status_code=400, detail=str(val_err))
    except Exception as e:
        logger.error(f"Chat execution failed: {str(e)}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"An internal error occurred: {str(e)}")

# --- Reset Endpoint ---
@app.post("/clear")
def reset_vector_store():
    """Deletes indices, clears session memories, and uploaded files."""
    logger.info("Resetting application storage index...")
    try:
        clear_index()
        # Delete uploaded files
        if os.path.exists(UPLOADS_DIR):
            for file in os.listdir(UPLOADS_DIR):
                file_path = os.path.join(UPLOADS_DIR, file)
                if os.path.isfile(file_path):
                    os.remove(file_path)
                    
        # Reset chat sessions
        chat_sessions.clear()
        return {"status": "success", "message": "Knowledge base index and chat history cleared successfully."}
    except Exception as e:
        logger.error(f"Error resetting database: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Reset operation failed: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", 10000))
    log_level = os.getenv("LOG_LEVEL", "info")
    
    logger.info(f"Starting server on http://{host}:{port}")
    uvicorn.run("app:app", host=host, port=port, log_level=log_level.lower(), reload=True)
