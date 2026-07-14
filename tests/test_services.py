import unittest
from unittest.mock import MagicMock, patch
from langchain_core.documents import Document
from services.chunker import split_documents
from services.retriever import tokenize_text, load_documents_metadata, save_documents_metadata
from services.llm import handle_llm_error

class TestServices(unittest.TestCase):

    def test_chunker_split_documents(self):
        """Verify chunker splits document and injects chunk_id."""
        docs = [
            Document(page_content="Hello world this is a test. " * 50, metadata={"file_name": "test.txt", "page": 1})
        ]
        chunks = split_documents(docs, chunk_size=100, chunk_overlap=10)
        self.assertTrue(len(chunks) > 1)
        for chunk in chunks:
            self.assertIn("chunk_id", chunk.metadata)
            self.assertEqual(chunk.metadata["file_name"], "test.txt")

    def test_retriever_tokenizer(self):
        """Verify retriever text tokenizer splits lowercase word tokens."""
        tokens = tokenize_text("Hello, World! BM25 retrieval.")
        self.assertEqual(tokens, ["hello", "world", "bm25", "retrieval"])

    @patch("services.retriever.DOC_METADATA_FILE", "vector_store/test_metadata.json")
    def test_document_metadata_save_load(self):
        """Verify doc metadata load and save operates cleanly."""
        test_meta = {
            "test_doc.pdf": {
                "file_name": "test_doc.pdf",
                "chunk_count": 5,
                "page_count": 2,
                "file_size": 1024
            }
        }
        
        save_documents_metadata(test_meta)
        loaded = load_documents_metadata()
        self.assertEqual(loaded["test_doc.pdf"]["chunk_count"], 5)
        self.assertEqual(loaded["test_doc.pdf"]["page_count"], 2)
        
        # Clean up test metadata file
        import os
        if os.path.exists("vector_store/test_metadata.json"):
            os.remove("vector_store/test_metadata.json")

    def test_handle_llm_error(self):
        """Verify that handle_llm_error translates exceptions correctly."""
        # 1. Ollama model 404 error
        err_404 = Exception("model 'llama3' not found (status code: 404)")
        friendly_404 = handle_llm_error(err_404, "ollama", "llama3")
        self.assertIn("not installed locally", friendly_404)
        self.assertIn("ollama pull llama3", friendly_404)

        # 2. Ollama connection refused error
        err_conn = Exception("Connection refused by localhost:11434")
        friendly_conn = handle_llm_error(err_conn, "ollama", "llama3")
        self.assertIn("Could not connect to the local Ollama service", friendly_conn)

        # 3. Gemini API key error
        err_gemini = Exception("API key expired or invalid API key")
        friendly_gemini = handle_llm_error(err_gemini, "gemini", "gemini-2.5-flash")
        self.assertIn("Gemini API execution failed", friendly_gemini)

if __name__ == "__main__":
    unittest.main()
