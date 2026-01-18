"""Test helper utilities and common functions."""

import tempfile
from pathlib import Path
from typing import Any, Dict, List
from unittest.mock import Mock

from langchain_core.documents import Document


def create_temp_file(content: str, suffix: str = ".txt") -> Path:
    """Create a temporary file with given content."""
    temp_file = tempfile.NamedTemporaryFile(mode="w", suffix=suffix, delete=False)
    temp_file.write(content)
    temp_file.close()
    return Path(temp_file.name)


def create_mock_document(
    content: str,
    source_file: str = "test.pdf",
    language: str = "en",
    **extra_metadata: Any,
) -> Document:
    """Create a mock Document with standard metadata."""
    metadata = {
        "source_file": source_file,
        "file_type": Path(source_file).suffix,
        "file_name": Path(source_file).name,
        "language": language,
        **extra_metadata,
    }
    return Document(page_content=content, metadata=metadata)


def create_mock_vectorstore_response(
    documents: List[Document], scores: List[float]
) -> List[tuple[Document, float]]:
    """Create a mock vector store search response."""
    return list(zip(documents, scores))


def assert_retry_behavior(mock_func: Mock, expected_calls: int = 3) -> None:
    """Assert that a function was called the expected number of times (for retry testing)."""
    assert (
        mock_func.call_count <= expected_calls
    ), f"Function called {mock_func.call_count} times, expected <= {expected_calls}"


def create_test_directory_structure(base_path: Path) -> Dict[str, Path]:
    """Create a test directory structure with sample files."""
    structure = {}

    # Create directories
    (base_path / "pdfs").mkdir(exist_ok=True)
    (base_path / "markdown").mkdir(exist_ok=True)
    (base_path / "other").mkdir(exist_ok=True)

    # Create test files
    pdf_file = base_path / "pdfs" / "test.pdf"
    pdf_file.write_text("Test PDF content")
    structure["pdf"] = pdf_file

    md_file = base_path / "markdown" / "test.md"
    md_file.write_text("# Test Markdown\n\nContent here.")
    structure["markdown"] = md_file

    txt_file = base_path / "other" / "test.txt"
    txt_file.write_text("Text file content")
    structure["txt"] = txt_file

    return structure


class MockChatModel:
    """Mock chat model for testing."""

    def __init__(self, response_content: str = "Mock response"):
        self.response_content = response_content
        self.call_count = 0

    def invoke(self, prompt: str) -> Mock:
        """Mock invoke method."""
        self.call_count += 1
        response = Mock()
        response.content = self.response_content
        return response


class MockEmbeddings:
    """Mock embeddings model for testing."""

    def __init__(self, dimension: int = 3):
        self.dimension = dimension
        self.call_count = 0

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Mock embed_documents method."""
        self.call_count += 1
        return [[0.1] * self.dimension for _ in texts]

    def embed_query(self, text: str) -> List[float]:
        """Mock embed_query method."""
        self.call_count += 1
        return [0.1] * self.dimension
