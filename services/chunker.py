import logging
from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)

def split_documents(documents: List[Document], chunk_size: int = 1000, chunk_overlap: int = 200) -> List[Document]:
    """
    Splits input documents into overlapping text chunks.
    Injects a unique chunk_id into the metadata of each chunk.
    """
    logger.info(f"Splitting {len(documents)} document pages/sections. Config: size={chunk_size}, overlap={chunk_overlap}")
    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", " ", ""]
    )
    
    try:
        chunks = splitter.split_documents(documents)
        
        # Inject unique chunk ID and ensure metadata keys are standardized
        for i, chunk in enumerate(chunks):
            file_name = chunk.metadata.get("file_name", "unknown")
            page = chunk.metadata.get("page", 1)
            chunk.metadata["chunk_id"] = f"{file_name}_p{page}_c{i}"
            
        logger.info(f"Successfully split documents into {len(chunks)} chunks")
        return chunks
        
    except Exception as e:
        logger.error(f"Error chunking documents: {str(e)}")
        raise e
