import os
import json
import pickle
import logging
import shutil
import re
from typing import List, Dict, Any, Optional
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi
from services.embeddings import get_embeddings

logger = logging.getLogger(__name__)

VECTOR_STORE_DIR = os.getenv("VECTOR_STORE_DIR", "vector_store")
FAISS_INDEX_DIR = os.path.join(VECTOR_STORE_DIR, "faiss")
BM25_CORPUS_FILE = os.path.join(VECTOR_STORE_DIR, "bm25_corpus.pkl")
DOC_METADATA_FILE = os.path.join(VECTOR_STORE_DIR, "documents_metadata.json")

def tokenize_text(text: str) -> List[str]:
    """Simple tokenizer for BM25 search."""
    return re.findall(r'\w+', text.lower())

def load_documents_metadata() -> Dict[str, Dict[str, Any]]:
    """Loads metadata about indexed documents."""
    if os.path.exists(DOC_METADATA_FILE):
        try:
            with open(DOC_METADATA_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Error loading document metadata: {str(e)}")
    return {}

def save_documents_metadata(metadata: Dict[str, Dict[str, Any]]) -> None:
    """Saves document metadata to disk."""
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    try:
        with open(DOC_METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
    except Exception as e:
        logger.error(f"Failed to save document metadata: {str(e)}")

def load_bm25_corpus() -> List[Document]:
    """Loads all indexed chunks (documents) from pickle."""
    if os.path.exists(BM25_CORPUS_FILE):
        try:
            with open(BM25_CORPUS_FILE, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            logger.error(f"Error loading BM25 corpus: {str(e)}")
    return []

def save_bm25_corpus(chunks: List[Document]) -> None:
    """Saves all chunks to pickle file."""
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    try:
        with open(BM25_CORPUS_FILE, "wb") as f:
            pickle.dump(chunks, f)
    except Exception as e:
        logger.error(f"Failed to save BM25 corpus: {str(e)}")

def get_vector_store(embedding_provider: str = "google") -> Optional[FAISS]:
    """Loads FAISS index from disk."""
    embeddings = get_embeddings(embedding_provider)
    if not os.path.exists(os.path.join(FAISS_INDEX_DIR, "index.faiss")):
        return None
    try:
        return FAISS.load_local(FAISS_INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    except Exception as e:
        logger.error(f"Error loading FAISS index: {str(e)}")
        return None

def index_documents(chunks: List[Document], embedding_provider: str = "google") -> None:
    """
    Indexes chunks in both FAISS (dense) and BM25 (sparse).
    Appends to existing database if it exists.
    Updates the document-level metadata json.
    """
    if not chunks:
        logger.warning("No chunks provided to index. Skipping index update.")
        return
        
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
    embeddings = get_embeddings(embedding_provider)
    
    # 1. Update FAISS Index
    db = get_vector_store(embedding_provider)
    if db is None:
        logger.info("Initializing new FAISS index")
        db = FAISS.from_documents(chunks, embeddings)
    else:
        logger.info("Appending to existing FAISS index")
        db.add_documents(chunks)
    db.save_local(FAISS_INDEX_DIR)
    
    # 2. Update BM25 Corpus
    existing_chunks = load_bm25_corpus()
    all_chunks = existing_chunks + chunks
    save_bm25_corpus(all_chunks)
    
    # 3. Update Document Metadata
    metadata = load_documents_metadata()
    for chunk in chunks:
        file_name = chunk.metadata.get("file_name", "unknown")
        if file_name not in metadata:
            metadata[file_name] = {
                "file_name": file_name,
                "chunk_count": 0,
                "page_count": 0,
                "file_size": 0
            }
        metadata[file_name]["chunk_count"] += 1
        page = chunk.metadata.get("page", 1)
        if page > metadata[file_name]["page_count"]:
            metadata[file_name]["page_count"] = page
            
    # Try fetching file sizes from uploads directory if files exist
    uploads_dir = os.getenv("UPLOADS_DIR", "uploads")
    for file_name in metadata.keys():
        path = os.path.join(uploads_dir, file_name)
        if os.path.exists(path):
            metadata[file_name]["file_size"] = os.path.getsize(path)
            
    save_documents_metadata(metadata)
    logger.info("Successfully indexed documents inside Hybrid Retriever.")

def search_similar_documents(query: str, k: int = 4, embedding_provider: str = "google") -> List[Document]:
    """
    Performs hybrid retrieval using Reciprocal Rank Fusion (RRF) 
    between FAISS similarity search and BM25 search.
    """
    # 1. Fetch dense candidates from FAISS
    db = get_vector_store(embedding_provider)
    dense_docs = []
    if db is not None:
        try:
            # Fetch k * 2 elements for candidate pooling
            dense_docs = db.similarity_search(query, k=max(k * 2, 10))
        except Exception as e:
            logger.error(f"Error during FAISS search: {str(e)}")
            
    # 2. Fetch sparse candidates from BM25
    corpus = load_bm25_corpus()
    sparse_docs = []
    if corpus:
        try:
            tokenized_corpus = [tokenize_text(doc.page_content) for doc in corpus]
            bm25 = BM25Okapi(tokenized_corpus)
            tokenized_query = tokenize_text(query)
            scores = bm25.get_scores(tokenized_query)
            
            # Sort corpus based on scores
            scored_corpus = sorted(zip(scores, corpus), key=lambda x: x[0], reverse=True)
            # Filter to top candidates
            sparse_docs = [doc for score, doc in scored_corpus[:max(k * 2, 10)] if score > 0]
        except Exception as e:
            logger.error(f"Error during BM25 search: {str(e)}")
            
    if not dense_docs and not sparse_docs:
        return []
        
    # 3. Reciprocal Rank Fusion (RRF)
    # RRF Score = Sum_over_systems( 1 / (60 + rank) )
    rrf_scores: Dict[str, float] = {}
    doc_map: Dict[str, Document] = {}
    
    # helper to process candidate list
    def apply_rrf(doc_list: List[Document]):
        for rank, doc in enumerate(doc_list):
            chunk_id = doc.metadata.get("chunk_id")
            if not chunk_id:
                # Fallback key if chunk_id is somehow missing
                chunk_id = doc.page_content[:100]
                
            doc_map[chunk_id] = doc
            if chunk_id not in rrf_scores:
                rrf_scores[chunk_id] = 0.0
            rrf_scores[chunk_id] += 1.0 / (60.0 + (rank + 1))
            
    apply_rrf(dense_docs)
    apply_rrf(sparse_docs)
    
    # Sort candidate keys by RRF score descending
    sorted_keys = sorted(rrf_scores.keys(), key=lambda x: rrf_scores[x], reverse=True)
    
    # Extract top k documents
    top_docs = [doc_map[key] for key in sorted_keys[:k]]
    logger.info(f"Hybrid search returned {len(top_docs)} docs for query: '{query[:30]}...'")
    return top_docs

def delete_document(file_name: str, embedding_provider: str = "google") -> bool:
    """
    Deletes all chunks of a document, re-indexes the remaining chunks, 
    and updates metadata.
    """
    logger.info(f"Request to delete document: {file_name}")
    
    # 1. Load full corpus
    corpus = load_bm25_corpus()
    if not corpus:
        return False
        
    # 2. Filter remaining chunks
    remaining_chunks = [chunk for chunk in corpus if chunk.metadata.get("file_name") != file_name]
    
    # 3. Clear indices
    clear_index()
    
    # 4. Rebuild from remaining chunks
    if remaining_chunks:
        index_documents(remaining_chunks, embedding_provider)
    else:
        # Re-initialize empty metadata if no documents left
        save_documents_metadata({})
        
    # 5. Delete raw file from uploads directory
    upload_path = os.path.join(os.getenv("UPLOADS_DIR", "uploads"), file_name)
    if os.path.exists(upload_path):
        try:
            os.remove(upload_path)
            logger.info(f"Removed physical upload file: {upload_path}")
        except Exception as e:
            logger.error(f"Failed to remove file {upload_path}: {str(e)}")
            
    # 6. Update metadata explicitly to remove this file name
    metadata = load_documents_metadata()
    if file_name in metadata:
        del metadata[file_name]
        save_documents_metadata(metadata)
        
    logger.info(f"Document {file_name} deleted and index rebuilt successfully.")
    return True

def clear_index() -> None:
    """Clears all indices and metadata files from disk."""
    if os.path.exists(VECTOR_STORE_DIR):
        try:
            shutil.rmtree(VECTOR_STORE_DIR)
            logger.info("Cleared entire vector store folder.")
        except Exception as e:
            logger.error(f"Failed to delete vector store directory: {str(e)}")
    os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
