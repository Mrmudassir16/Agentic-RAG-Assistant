import os
import logging
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_community.embeddings import OllamaEmbeddings

load_dotenv()
logger = logging.getLogger(__name__)

def get_embeddings(provider: str = "google"):
    """
    Returns the requested embedding model client.
    Supported providers: google, huggingface, ollama
    """
    provider = provider.lower().strip()
    logger.info(f"Initializing Embedding model: {provider}")

    if provider == "google":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key.strip() == "":
            logger.warning("GEMINI_API_KEY missing. Falling back to local HuggingFace embeddings.")
            return get_embeddings("huggingface")
        try:
            return GoogleGenerativeAIEmbeddings(
                model="models/gemini-embedding-001",
                google_api_key=api_key
            )
        except Exception as e:
            logger.error(f"Failed to initialize Google Generative AI Embeddings: {str(e)}. Falling back to HuggingFace.")
            return get_embeddings("huggingface")

    elif provider == "ollama":
        # Check for model name in environment or default to nomic-embed-text
        model_name = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text")
        try:
            return OllamaEmbeddings(
                model=model_name,
                base_url="http://localhost:11434"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Ollama Embeddings: {str(e)}. Falling back to HuggingFace.")
            return get_embeddings("huggingface")

    # Default to HuggingFace
    logger.info("Initializing HuggingFaceEmbeddings with all-MiniLM-L6-v2 (CPU)")
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        return HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={"device": "cpu"}
        )
    except ImportError:
        raise ValueError(
            "Local HuggingFace embeddings are not installed. "
            "Please make sure GEMINI_API_KEY is configured in your .env file to use Google Embeddings."
        )
