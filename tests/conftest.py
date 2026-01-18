"""Pytest configuration and shared fixtures."""

import tempfile
from pathlib import Path
from typing import Generator
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel

from scriptify.model.slide import Slide


@pytest.fixture
def temp_dir() -> Generator[Path, None, None]:
    """Create a temporary directory for tests."""
    with tempfile.TemporaryDirectory() as temp_dir:
        yield Path(temp_dir)


@pytest.fixture
def mock_embeddings() -> Mock:
    """Create a mock embeddings model."""
    mock = Mock(spec=Embeddings)
    mock.embed_documents.return_value = [[0.1, 0.2, 0.3]] * 5
    mock.embed_query.return_value = [0.1, 0.2, 0.3]
    return mock


@pytest.fixture
def mock_chat_model() -> Mock:
    """Create a mock chat model."""
    mock = Mock(spec=BaseChatModel)
    mock_response = Mock()
    mock_response.content = "Test response"
    mock.invoke.return_value = mock_response
    return mock


@pytest.fixture
def sample_documents() -> list[Document]:
    """Create sample documents for testing."""
    return [
        Document(
            page_content="This is a test document about databases.",
            metadata={
                "source_file": "/test/doc1.pdf",
                "file_type": ".pdf",
                "file_name": "doc1.pdf",
                "language": "en",
            },
        ),
        Document(
            page_content="This document covers distributed systems concepts.",
            metadata={
                "source_file": "/test/doc2.pdf",
                "file_type": ".pdf",
                "file_name": "doc2.pdf",
                "language": "en",
            },
        ),
    ]


@pytest.fixture
def sample_slides() -> list[Slide]:
    """Create sample slides for testing."""
    return [
        Slide(
            slide_number=1,
            from_sec=0.0,
            to_sec=30.0,
            slide_path="/test/slide1.pdf",
            slide_markdown="# Introduction\nThis is an introduction slide.",
            commentary="This slide introduces the topic",
            commentary_summary="Introduction to the topic",
        ),
        Slide(
            slide_number=2,
            from_sec=30.0,
            to_sec=60.0,
            slide_path="/test/slide2.pdf",
            slide_markdown="## Key Concepts\n- Concept 1\n- Concept 2",
            commentary="Here we discuss key concepts",
            commentary_summary="Overview of key concepts",
        ),
    ]


@pytest.fixture
def sample_pdf_content(temp_dir: Path) -> Path:
    """Create a sample PDF file for testing."""
    pdf_path = temp_dir / "test.pdf"
    # Create a simple text file (mock PDF)
    pdf_path.write_text("Test PDF content for testing document loading.")
    return pdf_path


@pytest.fixture
def sample_markdown_content(temp_dir: Path) -> Path:
    """Create a sample Markdown file for testing."""
    md_path = temp_dir / "test.md"
    md_path.write_text("# Test Markdown\n\nThis is test markdown content.")
    return md_path


@pytest.fixture
def mock_vectorstore() -> Mock:
    """Create a mock vector store."""
    mock = Mock()
    mock.add_documents.return_value = None
    mock.similarity_search_with_score.return_value = [
        (
            Document(page_content="Test result", metadata={"source_file": "test.pdf"}),
            0.8,
        ),
    ]
    mock.similarity_search.return_value = [
        Document(page_content="Test result", metadata={"source_file": "test.pdf"}),
    ]
    return mock


@pytest.fixture
def valid_xml_blocks() -> str:
    """Valid XML blocks for testing."""
    return """<add id="0">New content block</add>
<update id="1">Updated content</update>
<delete id="2"></delete>"""


@pytest.fixture
def invalid_xml_blocks() -> str:
    """Invalid XML blocks for testing."""
    return """<add id="0">Unclosed tag
<update id="1">Missing end tag
<delete id="2">Content</delete>"""
