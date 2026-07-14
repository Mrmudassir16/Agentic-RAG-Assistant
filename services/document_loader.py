import os
import logging
from typing import List
from langchain_core.documents import Document
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader

logger = logging.getLogger(__name__)

def load_document(file_path: str) -> List[Document]:
    """
    Loads document based on file extension and returns a list of LangChain Document objects.
    Supported extensions: .pdf, .docx, .txt, .md
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    ext = os.path.splitext(file_path)[1].lower()
    filename = os.path.basename(file_path)
    
    logger.info(f"Loading document: {filename} with extension: {ext}")
    
    documents: List[Document] = []
    try:
        if ext == ".pdf":
            loader = PyPDFLoader(file_path)
            documents = loader.load()
            for i, doc in enumerate(documents):
                doc.metadata["file_name"] = filename
                # If page is in metadata (PyPDFLoader indexes from 0), convert to 1-based index
                if "page" in doc.metadata:
                    try:
                        doc.metadata["page"] = int(doc.metadata["page"]) + 1
                    except (ValueError, TypeError):
                        doc.metadata["page"] = i + 1
                else:
                    doc.metadata["page"] = i + 1
        elif ext == ".docx":
            loader = Docx2txtLoader(file_path)
            documents = loader.load()
            for doc in documents:
                doc.metadata["file_name"] = filename
                doc.metadata["page"] = 1
        elif ext in [".txt", ".md"]:
            loader = TextLoader(file_path, encoding="utf-8")
            documents = loader.load()
            for doc in documents:
                doc.metadata["file_name"] = filename
                doc.metadata["page"] = 1
        else:
            raise ValueError(f"Unsupported file format: {ext}")
            
        logger.info(f"Successfully loaded {len(documents)} pages/sections from {filename}")
        
        # Check if any text was actually extracted
        total_text = "".join(doc.page_content for doc in documents).strip()
        if not total_text:
            logger.warning(f"No text content could be extracted from {filename}")
            return []
            
        return documents
        
    except Exception as e:
        logger.error(f"Error loading file {file_path}: {str(e)}")
        raise e
