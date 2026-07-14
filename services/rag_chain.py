import logging
from typing import Dict, Any, List, Optional
from services.llm import get_llm, handle_llm_error
from services.retriever import search_similar_documents

logger = logging.getLogger(__name__)

def generate_rag_response(
    query: str,
    provider: str = "gemini",
    model: str = "gemini-2.5-flash",
    chat_history: Optional[List[Dict[str, str]]] = None,
    embedding_provider: str = "google"
) -> Dict[str, Any]:
    """
    Retrieves document chunks, structures a contextual prompt,
    calls the selected LLM provider, and returns the response with citations.
    """
    logger.info(f"Generating RAG response for query: {query} with provider: {provider}, model: {model}")
    
    # 1. Retrieve similar chunks from Hybrid index
    docs = search_similar_documents(query, k=4, embedding_provider=embedding_provider)
    
    if not docs:
        return {
            "answer": "No documents have been indexed yet. Please upload documents (.pdf, .docx, .txt, .md) to build the database.",
            "citations": []
        }
        
    # 2. Build the context string and citations list
    context_segments = []
    citations = []
    
    for i, doc in enumerate(docs):
        ref_num = i + 1
        file_name = doc.metadata.get("file_name", "unknown")
        page = doc.metadata.get("page", 1)
        
        context_segments.append(f"--- START SOURCE {ref_num} (File: {file_name}, Page: {page}) ---\n{doc.page_content}\n--- END SOURCE {ref_num} ---")
        
        citations.append({
            "ref_id": ref_num,
            "file_name": file_name,
            "page_number": page,
            "chunk_text": doc.page_content
        })
        
    context_str = "\n\n".join(context_segments)
    
    # 3. Incorporate chat history
    history_str = ""
    if chat_history:
        for msg in chat_history[-6:]:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            history_str += f"{role.capitalize()}: {content}\n"
            
    # 4. Formulate the system prompt
    prompt = (
        "You are a helpful AI Knowledge Assistant. You answer questions based strictly on the provided Context. "
        "If the answer cannot be determined from the Context, state that you do not know and need more information. "
        "When you use information from a source, you MUST cite it inline using brackets like [Source 1], [Source 2], etc. "
        "Do not invent facts or cite sources that are not explicitly provided in the Context.\n\n"
        f"Conversation History:\n{history_str}\n"
        f"Context:\n{context_str}\n\n"
        f"User Question: {query}\n\n"
        "AI Answer:"
    )
    
    try:
        # Initialize selected model
        llm = get_llm(provider=provider, model=model, temperature=0.2)
        response = llm.invoke(prompt).content
        
        return {
            "answer": response.strip(),
            "citations": citations
        }
    except Exception as e:
        logger.error(f"Error executing RAG chain: {str(e)}")
        friendly_error = handle_llm_error(e, provider, model)
        return {
            "answer": f"Sorry, an error occurred while processing the request: {friendly_error}",
            "citations": []
        }
