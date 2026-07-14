import os
import logging
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
try:
    from langchain_community.chat_models.ollama import ChatOllama
except ImportError:
    try:
        from langchain_community.chat_models import ChatOllama
    except ImportError:
        try:
            from langchain_ollama import ChatOllama
        except ImportError:
            ChatOllama = None
# Ollama integration loaded successfully.
# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

def get_llm(provider: str = "gemini", model: str = "gemini-2.5-flash", temperature: float = 0.0):
    """
    Model Factory to return appropriate LLM based on provider and model name.
    Supported providers: gemini, groq, openrouter, ollama
    """
    provider = provider.lower().strip()
    logger.info(f"Initializing LLM provider: {provider}, model: {model}, temp: {temperature}")

    if provider == "gemini":
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key or api_key.strip() == "":
            raise ValueError("GEMINI_API_KEY is not configured in .env file.")
        return ChatGoogleGenerativeAI(
            model=model,
            temperature=temperature,
            google_api_key=api_key
        )

    elif provider == "groq":
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key or api_key.strip() == "":
            raise ValueError("GROQ_API_KEY is not configured in .env file.")
        return ChatGroq(
            model=model,
            temperature=temperature,
            groq_api_key=api_key
        )

    elif provider == "openrouter":
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key or api_key.strip() == "":
            raise ValueError("OPENROUTER_API_KEY is not configured in .env file.")
        return ChatOpenAI(
            model=model,
            temperature=temperature,
            openai_api_key=api_key,
            openai_api_base="https://openrouter.ai/api/v1",
            default_headers={
                "HTTP-Referer": "http://localhost:10000",
                "X-Title": "Agentic RAG Assistant"
            }
        )

    elif provider == "ollama":
        if ChatOllama is None:
            raise ValueError(
                "Ollama integration is not available in your LangChain installation. "
                "Please run: pip install langchain-ollama"
            )
        # local Ollama instance
        return ChatOllama(
            model=model,
            temperature=temperature,
            base_url="http://localhost:11434"
        )


    else:
        raise ValueError(f"Unsupported LLM provider: '{provider}'")


def handle_llm_error(e: Exception, provider: str, model: str) -> str:
    """
    Translates common LLM provider exception messages into clean, user-friendly instructions.
    """
    err_msg = str(e)
    provider_lower = provider.lower().strip()

    if provider_lower == "ollama":
        # Check for model not found (404)
        if "not found" in err_msg.lower() or "404" in err_msg:
            return (
                f"The Ollama model '{model}' is not installed locally. "
                f"Please open your command prompt/terminal and run: `ollama pull {model}` to download it."
            )
        # Check for connection issues
        if any(term in err_msg.lower() for term in ["connection", "refused", "connect", "unreachable", "maxretryerror"]):
            return (
                "Could not connect to the local Ollama service. "
                "Please make sure the Ollama application is running on your machine (http://localhost:11434). "
                "Refer to the OLLAMA_GUIDE.md for setup instructions."
            )
        return f"Ollama service error: {err_msg}"

    elif provider_lower == "gemini":
        if any(term in err_msg.lower() for term in ["api key", "apikey", "invalid", "api_key"]):
            return "Gemini API execution failed. Please verify that your GEMINI_API_KEY in the .env file is correct and active."

    elif provider_lower == "groq":
        if any(term in err_msg.lower() for term in ["api key", "apikey", "unauthorized", "invalid", "api_key"]):
            return "Groq API execution failed. Please verify that your GROQ_API_KEY in the .env file is configured."

    elif provider_lower == "openrouter":
        if any(term in err_msg.lower() for term in ["api key", "apikey", "unauthorized", "invalid", "api_key"]):
            return "OpenRouter API execution failed. Please verify that your OPENROUTER_API_KEY in the .env file is configured."

    return err_msg
