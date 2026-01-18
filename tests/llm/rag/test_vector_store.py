"""Tests for VectorStore functionality."""

from pathlib import Path
from unittest.mock import Mock, patch

import pytest
from langchain_core.documents import Document

from scriptify.core.llm.rag.vector_store import VectorStore


class TestVectorStoreInitialization:
    """Tests for VectorStore initialization."""

    def test_successful_initialization(self, mock_embeddings, temp_dir):
        """Test successful VectorStore initialization."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma") as mock_chroma:
            mock_vectorstore = Mock()
            mock_chroma.return_value = mock_vectorstore

            vs = VectorStore(
                tag="test",
                embeddings=mock_embeddings,
                persist_directory=str(temp_dir),
                chunk_size=500,
                chunk_overlap=100,
            )

            assert vs.tag == "test"
            assert vs.chunk_size == 500
            assert vs.chunk_overlap == 100
            assert vs.persist_directory == str(temp_dir)
            assert vs.collection_name == "collection_test"

    def test_empty_tag_raises_error(self, mock_embeddings):
        """Test that empty tag raises ValueError."""
        with pytest.raises(ValueError, match="Tag must be a non-empty string"):
            VectorStore(tag="", embeddings=mock_embeddings)

    def test_chunk_size_adjustment(self, mock_embeddings, temp_dir):
        """Test that chunk size is adjusted to minimum."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma"):
            vs = VectorStore(
                tag="test",
                embeddings=mock_embeddings,
                persist_directory=str(temp_dir),
                chunk_size=50,  # Below minimum
            )
            assert vs.chunk_size == 100  # Should be adjusted to minimum

    def test_chunk_overlap_adjustment(self, mock_embeddings, temp_dir):
        """Test that chunk overlap is adjusted to reasonable value."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma"):
            vs = VectorStore(
                tag="test",
                embeddings=mock_embeddings,
                persist_directory=str(temp_dir),
                chunk_size=200,
                chunk_overlap=150,  # Too large
            )
            assert vs.chunk_overlap == 100  # Should be chunk_size // 2


class TestVectorStoreMaterialChecking:
    """Tests for material existence checking."""

    @pytest.fixture
    def vector_store(self, mock_embeddings, temp_dir):
        """Create a VectorStore instance for testing."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma") as mock_chroma:
            mock_vectorstore = Mock()
            mock_chroma.return_value = mock_vectorstore

            vs = VectorStore(
                tag="test", embeddings=mock_embeddings, persist_directory=str(temp_dir)
            )
            vs.vectorstore = mock_vectorstore
            return vs

    def test_material_exists(self, vector_store):
        """Test checking if material already exists."""
        # Mock search results that indicate material exists
        mock_doc = Mock()
        mock_doc.metadata = {"vector_store_tag": "test"}
        vector_store.vectorstore.similarity_search.return_value = [mock_doc]

        result = vector_store._is_material_already_added(Path("/test/file.pdf"))
        assert result is True

    def test_material_does_not_exist(self, vector_store):
        """Test checking if material does not exist."""
        # Mock empty search results
        vector_store.vectorstore.similarity_search.return_value = []

        result = vector_store._is_material_already_added(Path("/test/file.pdf"))
        assert result is False

    def test_material_check_with_different_tag(self, vector_store):
        """Test that materials with different tags are not considered existing."""
        # Mock search results with different tag
        mock_doc = Mock()
        mock_doc.metadata = {"vector_store_tag": "different_tag"}
        vector_store.vectorstore.similarity_search.return_value = [mock_doc]

        result = vector_store._is_material_already_added(Path("/test/file.pdf"))
        assert result is False

    def test_material_check_exception_handling(self, vector_store):
        """Test exception handling in material checking."""
        vector_store.vectorstore.similarity_search.side_effect = Exception(
            "Search failed"
        )

        result = vector_store._is_material_already_added(Path("/test/file.pdf"))
        assert result is False  # Should default to False on exception


class TestVectorStoreDocumentLoading:
    """Tests for document loading with retry logic."""

    @pytest.fixture
    def vector_store(self, mock_embeddings, temp_dir):
        """Create a VectorStore instance for testing."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma") as mock_chroma:
            mock_vectorstore = Mock()
            mock_chroma.return_value = mock_vectorstore

            vs = VectorStore(
                tag="test", embeddings=mock_embeddings, persist_directory=str(temp_dir)
            )
            vs.vectorstore = mock_vectorstore
            return vs

    @patch("scriptify.core.llm.rag.vector_store.PyPDFLoader")
    @patch("scriptify.core.llm.rag.vector_store.detect")
    def test_load_pdf_document(
        self, mock_detect, mock_pdf_loader, vector_store, sample_pdf_content
    ):
        """Test loading PDF document."""
        # Mock loader and language detection
        mock_loader = Mock()
        mock_doc = Document(page_content="Test PDF content", metadata={})
        mock_loader.load.return_value = [mock_doc]
        mock_pdf_loader.return_value = mock_loader
        mock_detect.return_value = "en"

        result = vector_store._load_document(sample_pdf_content)

        assert len(result) == 1
        assert result[0].page_content == "Test PDF content"
        assert result[0].metadata["source_file"] == str(sample_pdf_content)
        assert result[0].metadata["language"] == "en"
        assert result[0].metadata["file_type"] == ".pdf"

    @patch("scriptify.core.llm.rag.vector_store.UnstructuredMarkdownLoader")
    @patch("scriptify.core.llm.rag.vector_store.detect")
    def test_load_markdown_document(
        self, mock_detect, mock_md_loader, vector_store, sample_markdown_content
    ):
        """Test loading Markdown document."""
        # Mock loader and language detection
        mock_loader = Mock()
        mock_doc = Document(page_content="# Test Markdown", metadata={})
        mock_loader.load.return_value = [mock_doc]
        mock_md_loader.return_value = mock_loader
        mock_detect.return_value = "en"

        result = vector_store._load_document(sample_markdown_content)

        assert len(result) == 1
        assert result[0].page_content == "# Test Markdown"
        assert result[0].metadata["file_type"] == ".md"

    def test_load_nonexistent_file_raises_error(self, vector_store):
        """Test that loading nonexistent file raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            vector_store._load_document(Path("/nonexistent/file.pdf"))

    def test_load_unsupported_file_raises_error(self, vector_store, temp_dir):
        """Test that loading unsupported file type raises ValueError."""
        txt_file = temp_dir / "test.txt"
        txt_file.write_text("Test content")

        with pytest.raises(ValueError, match="Unsupported file type"):
            vector_store._load_document(txt_file)

    @patch("scriptify.core.llm.rag.vector_store.PyPDFLoader")
    def test_load_document_no_content_raises_error(
        self, mock_pdf_loader, vector_store, sample_pdf_content
    ):
        """Test that document with no content raises ValueError."""
        mock_loader = Mock()
        mock_loader.load.return_value = []  # No documents loaded
        mock_pdf_loader.return_value = mock_loader

        with pytest.raises(ValueError, match="No content loaded"):
            vector_store._load_document(sample_pdf_content)

    @patch("scriptify.core.llm.rag.vector_store.PyPDFLoader")
    @patch("scriptify.core.llm.rag.vector_store.detect")
    def test_load_document_language_detection_failure(
        self, mock_detect, mock_pdf_loader, vector_store, sample_pdf_content
    ):
        """Test language detection failure defaults to English."""
        mock_loader = Mock()
        mock_doc = Document(page_content="Test content", metadata={})
        mock_loader.load.return_value = [mock_doc]
        mock_pdf_loader.return_value = mock_loader
        from langdetect import LangDetectException

        mock_detect.side_effect = LangDetectException(
            "ERROR", "Language detection failed"
        )

        result = vector_store._load_document(sample_pdf_content)

        assert result[0].metadata["language"] == "en"  # Should default to English

    def test_retry_decorator_on_load_document(self, vector_store):
        """Test that _load_document has retry decorator applied."""
        assert hasattr(vector_store._load_document, "__wrapped__")


class TestVectorStoreBatchOperations:
    """Tests for batch operations with retry logic."""

    @pytest.fixture
    def vector_store(self, mock_embeddings, temp_dir):
        """Create a VectorStore instance for testing."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma") as mock_chroma:
            mock_vectorstore = Mock()
            mock_chroma.return_value = mock_vectorstore

            vs = VectorStore(
                tag="test", embeddings=mock_embeddings, persist_directory=str(temp_dir)
            )
            vs.vectorstore = mock_vectorstore
            return vs

    def test_add_chunks_to_vectorstore(self, vector_store, sample_documents):
        """Test adding chunks to vector store in batches."""
        # Create more documents to test batching
        many_documents = (
            sample_documents * 150
        )  # 300 documents to trigger multiple batches

        vector_store._add_chunks_to_vectorstore(many_documents)

        # Should be called multiple times due to batching (batch_size = 100)
        assert vector_store.vectorstore.add_documents.call_count == 3


class TestVectorStoreQuerying:
    """Tests for vector store querying with retry logic."""

    @pytest.fixture
    def vector_store(self, mock_embeddings, temp_dir):
        """Create a VectorStore instance for testing."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma") as mock_chroma:
            mock_vectorstore = Mock()
            mock_chroma.return_value = mock_vectorstore

            vs = VectorStore(
                tag="test", embeddings=mock_embeddings, persist_directory=str(temp_dir)
            )
            vs.vectorstore = mock_vectorstore
            return vs

    def test_successful_query(self, vector_store):
        """Test successful query execution."""
        # Mock search results
        mock_doc = Document(
            page_content="Test result", metadata={"source_file": "test.pdf"}
        )
        vector_store.vectorstore.similarity_search_with_score.return_value = [
            (mock_doc, 0.2)
        ]  # 0.2 distance = 0.8 similarity

        results = vector_store.query("test query")

        assert len(results) == 1
        assert "Test result" in results[0][0]
        assert results[0][1] == 0.8  # Similarity score

    def test_query_with_score_threshold(self, vector_store):
        """Test query with score threshold filtering."""
        # Mock search results with different scores
        mock_doc1 = Document(
            page_content="High score result", metadata={"source_file": "test.pdf"}
        )
        mock_doc2 = Document(
            page_content="Low score result", metadata={"source_file": "test.pdf"}
        )
        vector_store.vectorstore.similarity_search_with_score.return_value = [
            (mock_doc1, 0.1),  # 0.9 similarity
            (mock_doc2, 0.8),  # 0.2 similarity
        ]

        results = vector_store.query("test query", score_threshold=0.5)

        # Only high score result should be returned
        assert len(results) == 1
        assert "High score result" in results[0][0]

    def test_empty_query_raises_error(self, vector_store):
        """Test that empty query raises ValueError."""
        with pytest.raises(ValueError, match="Query cannot be empty"):
            vector_store.query("")

    def test_query_parameter_adjustment(self, vector_store):
        """Test that query parameters are adjusted to reasonable bounds."""
        vector_store.vectorstore.similarity_search_with_score.return_value = []

        # Test k parameter adjustment
        vector_store.query("test", k=200)  # Should be adjusted to 100
        vector_store.query("test", k=-5)  # Should be adjusted to 1

        # Verify calls were made (parameters would be adjusted internally)
        assert vector_store.vectorstore.similarity_search_with_score.call_count == 2

    def test_execute_query_with_retry_decorator(self, vector_store):
        """Test that _execute_query has retry decorator applied."""
        assert hasattr(vector_store._execute_query, "__wrapped__")


class TestVectorStoreMaterialProcessing:
    """Tests for material processing (files and directories)."""

    @pytest.fixture
    def vector_store(self, mock_embeddings, temp_dir):
        """Create a VectorStore instance for testing."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma") as mock_chroma:
            mock_vectorstore = Mock()
            mock_chroma.return_value = mock_vectorstore

            vs = VectorStore(
                tag="test", embeddings=mock_embeddings, persist_directory=str(temp_dir)
            )
            vs.vectorstore = mock_vectorstore
            return vs

    def test_add_material_nonexistent_path_raises_error(self, vector_store):
        """Test that adding nonexistent material raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            vector_store.add_material(Path("/nonexistent/path"))

    @patch.object(VectorStore, "_load_document")
    @patch.object(VectorStore, "_is_material_already_added")
    def test_process_single_file_skip_existing(
        self, mock_is_added, mock_load, vector_store, sample_pdf_content
    ):
        """Test processing single file with skip_existing=True."""
        mock_is_added.return_value = True  # File already exists

        docs, skipped = vector_store._process_single_file(
            sample_pdf_content, skip_existing=True
        )

        assert len(docs) == 0
        assert len(skipped) == 1
        assert skipped[0] == sample_pdf_content
        mock_load.assert_not_called()

    @patch.object(VectorStore, "_load_document")
    @patch.object(VectorStore, "_is_material_already_added")
    def test_process_single_file_dont_skip(
        self,
        mock_is_added,
        mock_load,
        vector_store,
        sample_pdf_content,
        sample_documents,
    ):
        """Test processing single file with skip_existing=False."""
        mock_is_added.return_value = True  # File exists but we don't skip
        mock_load.return_value = sample_documents

        docs, skipped = vector_store._process_single_file(
            sample_pdf_content, skip_existing=False
        )

        assert len(docs) == 2  # From sample_documents
        assert len(skipped) == 0
        mock_load.assert_called_once()


class TestVectorStoreUtilityMethods:
    """Tests for utility methods."""

    @pytest.fixture
    def vector_store(self, mock_embeddings, temp_dir):
        """Create a VectorStore instance for testing."""
        with patch("scriptify.core.llm.rag.vector_store.Chroma") as mock_chroma:
            mock_vectorstore = Mock()
            mock_chroma.return_value = mock_vectorstore

            vs = VectorStore(
                tag="test", embeddings=mock_embeddings, persist_directory=str(temp_dir)
            )
            vs.vectorstore = mock_vectorstore
            return vs

    def test_get_available_languages(self, vector_store):
        """Test getting available languages from vector store."""
        # Mock collection and metadata
        mock_collection = Mock()
        mock_collection.get.return_value = {
            "metadatas": [
                {"language": "en"},
                {"language": "de"},
                {"language": "en"},  # Duplicate
                {"language": "fr"},
                {},  # No language field
            ]
        }
        vector_store.vectorstore._collection = mock_collection

        languages = vector_store.get_available_languages()

        assert sorted(languages) == ["de", "en", "fr"]

    def test_get_available_languages_no_collection(self, vector_store):
        """Test getting languages when collection is not accessible."""
        vector_store.vectorstore._collection = None

        languages = vector_store.get_available_languages()
        assert languages == []

    def test_get_collection_stats(self, vector_store):
        """Test getting collection statistics."""
        # Mock collection with count method
        mock_collection = Mock()
        mock_collection.count.return_value = 100
        vector_store.vectorstore._collection = mock_collection

        stats = vector_store.get_collection_stats()

        assert stats["document_count"] == 100
        assert stats["collection_name"] == "collection_test"
        assert stats["tag"] == "test"
        assert stats["chunk_size"] == 1000
        assert stats["chunk_overlap"] == 200

    def test_delete_collection(self, vector_store):
        """Test deleting collection."""
        vector_store.delete_collection()
        vector_store.vectorstore.delete_collection.assert_called_once()

    def test_delete_collection_with_error(self, vector_store):
        """Test delete collection error handling."""
        vector_store.vectorstore.delete_collection.side_effect = Exception(
            "Delete failed"
        )

        with pytest.raises(ValueError, match="Failed to delete collection"):
            vector_store.delete_collection()
