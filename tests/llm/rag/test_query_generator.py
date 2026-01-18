"""Tests for RAGQueryGenerator functionality."""

from unittest.mock import Mock, patch

import pytest

from scriptify.core.llm.rag.query_generator import RAGQueryGenerator
from scriptify.core.llm.rag.vector_store import VectorStore


class TestRAGQueryGeneratorInitialization:
    """Tests for RAGQueryGenerator initialization."""

    @pytest.fixture
    def mock_vectorstore(self):
        """Create a mock vector store."""
        mock_vs = Mock(spec=VectorStore)
        mock_vs.get_available_languages.return_value = ["en", "de"]
        return mock_vs

    def test_successful_initialization(self, mock_chat_model, mock_vectorstore):
        """Test successful RAGQueryGenerator initialization."""
        generator = RAGQueryGenerator(
            tag="test", chat_model=mock_chat_model, vector_store=mock_vectorstore
        )

        assert generator.tag == "test"
        assert generator.chat_model == mock_chat_model
        assert generator.vector_store == mock_vectorstore
        assert generator.languages == ["en", "de"]

    def test_initialization_with_no_languages(self, mock_chat_model, mock_vectorstore):
        """Test initialization when vector store has no languages."""
        mock_vectorstore.get_available_languages.return_value = []

        generator = RAGQueryGenerator(
            tag="test", chat_model=mock_chat_model, vector_store=mock_vectorstore
        )

        assert generator.languages == ["en"]  # Should default to English


class TestRAGQueryGeneration:
    """Tests for RAG query generation."""

    @pytest.fixture
    def generator(self, mock_chat_model, mock_vectorstore):
        """Create a RAGQueryGenerator instance for testing."""
        mock_vectorstore.get_available_languages.return_value = ["en"]
        return RAGQueryGenerator(
            tag="test", chat_model=mock_chat_model, vector_store=mock_vectorstore
        )

    def test_generate_queries_success(self, generator):
        """Test successful query generation."""
        slide_content = "# Introduction\nThis is about databases."

        # Mock chat model response
        generator.chat_model.invoke.return_value.content = (
            "database fundamentals\nSQL basics\ndata modeling"
        )

        queries = generator._generate_queries(slide_content, "en")

        assert len(queries) == 3
        assert queries == ["database fundamentals", "SQL basics", "data modeling"]
        generator.chat_model.invoke.assert_called_once()

    def test_generate_queries_with_empty_content(self, generator):
        """Test query generation with empty content."""
        queries = generator._generate_queries("", "en")
        assert queries == []
        generator.chat_model.invoke.assert_not_called()

    def test_generate_queries_with_whitespace_content(self, generator):
        """Test query generation with whitespace-only content."""
        queries = generator._generate_queries("   \n\t  ", "en")
        assert queries == []
        generator.chat_model.invoke.assert_not_called()

    def test_generate_queries_with_empty_response(self, generator):
        """Test query generation with empty chat model response."""
        generator.chat_model.invoke.return_value.content = ""

        queries = generator._generate_queries("test content", "en")
        assert queries == []

    def test_generate_queries_handles_different_response_types(self, generator):
        """Test query generation handles different response object types."""
        slide_content = "test content"

        # Test with .text attribute
        mock_response = Mock()
        mock_response.content = None
        mock_response.text = "query from text attribute"
        generator.chat_model.invoke.return_value = mock_response

        queries = generator._generate_queries(slide_content, "en")
        assert queries == ["query from text attribute"]

    def test_generate_queries_handles_callable_text(self, generator):
        """Test query generation handles callable text attribute."""
        slide_content = "test content"

        mock_response = Mock()
        mock_response.content = None
        mock_response.text = Mock(return_value="callable text result")
        generator.chat_model.invoke.return_value = mock_response

        queries = generator._generate_queries(slide_content, "en")
        assert queries == ["callable text result"]

    def test_generate_queries_limits_to_max_queries(self, generator):
        """Test that query generation limits to maximum number of queries."""
        slide_content = "test content"

        # Return more than 6 queries (should be limited to 3)
        long_response = "\n".join([f"query {i}" for i in range(10)])
        generator.chat_model.invoke.return_value.content = long_response

        queries = generator._generate_queries(slide_content, "en")
        assert len(queries) <= 3  # Should be limited

    def test_generate_queries_with_retry_decorator(self, generator):
        """Test that _generate_queries has retry decorator applied."""
        assert hasattr(generator._generate_queries, "__wrapped__")

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_generate_queries_formats_slides_correctly(
        self, mock_format, generator, sample_slides
    ):
        """Test that slides are formatted correctly before query generation."""
        mock_format.return_value = "formatted slide content"
        generator.chat_model.invoke.return_value.content = "test query"

        generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )

        mock_format.assert_called_once_with(sample_slides)


class TestRAGQueryAndRetrieval:
    """Tests for complete query generation and retrieval workflow."""

    @pytest.fixture
    def generator(self, mock_chat_model, mock_vectorstore):
        """Create a RAGQueryGenerator instance for testing."""
        mock_vectorstore.get_available_languages.return_value = ["en", "de"]
        return RAGQueryGenerator(
            tag="test", chat_model=mock_chat_model, vector_store=mock_vectorstore
        )

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_complete_workflow_success(self, mock_format, generator, sample_slides):
        """Test complete query generation and retrieval workflow."""
        # Mock slide formatting
        mock_format.return_value = "Test slide content"

        # Mock query generation for both languages
        generator.chat_model.invoke.return_value.content = "database query\nSQL query"

        # Mock vector store query results
        generator.vector_store.query.return_value = [
            ("Result 1 content", 0.9),
            ("Result 2 content", 0.8),
        ]

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.2
        )

        assert len(results) == 2
        assert "Result 1 content" in results
        assert "Result 2 content" in results

        # Should generate queries for both languages (en, de)
        assert generator.chat_model.invoke.call_count == 2

        # Should query vector store for each generated query
        expected_queries = 4  # 2 queries per language * 2 languages
        assert generator.vector_store.query.call_count == expected_queries

    def test_empty_slides_returns_empty_list(self, generator):
        """Test that empty slides list returns empty results."""
        results = generator.generate_rag_queries_and_retrieve(
            [], max_sources=5, score_threshold=0.3
        )
        assert results == []

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_empty_slide_content_returns_empty_list(
        self, mock_format, generator, sample_slides
    ):
        """Test that empty slide content returns empty results."""
        mock_format.return_value = ""

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )
        assert results == []

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_no_queries_generated_returns_empty_list(
        self, mock_format, generator, sample_slides
    ):
        """Test that when no queries are generated, empty list is returned."""
        mock_format.return_value = "Test content"
        generator.chat_model.invoke.return_value.content = ""  # No queries generated

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )
        assert results == []

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_vector_store_query_failure_handled(
        self, mock_format, generator, sample_slides
    ):
        """Test that vector store query failures are handled gracefully."""
        mock_format.return_value = "Test content"
        generator.chat_model.invoke.return_value.content = "test query"

        # Mock vector store to raise exception
        generator.vector_store.query.side_effect = Exception("Query failed")

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )
        assert results == []  # Should return empty list, not raise exception

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_max_sources_limiting(self, mock_format, generator, sample_slides):
        """Test that max_sources parameter limits results properly."""
        mock_format.return_value = "Test content"
        generator.chat_model.invoke.return_value.content = "test query"

        # Mock many results from vector store
        many_results = [(f"Result {i}", 0.9 - i * 0.1) for i in range(10)]
        generator.vector_store.query.return_value = many_results

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=3, score_threshold=0.3  # Limit to 3
        )

        assert len(results) <= 3

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_score_threshold_filtering(self, mock_format, generator, sample_slides):
        """Test that score_threshold parameter is passed correctly."""
        mock_format.return_value = "Test content"
        generator.chat_model.invoke.return_value.content = "test query"

        generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.7
        )

        # Check that vector store query was called with correct threshold
        generator.vector_store.query.assert_called_with(
            query="test query", k=5, score_threshold=0.7
        )

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_duplicate_removal(self, mock_format, generator, sample_slides):
        """Test that duplicate results are removed."""
        mock_format.return_value = "Test content"
        generator.chat_model.invoke.return_value.content = "test query"

        # Mock duplicate results
        duplicate_results = [
            ("Same result", 0.9),
            ("Different result", 0.8),
            ("Same result", 0.7),  # Duplicate
        ]
        generator.vector_store.query.return_value = duplicate_results

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )

        # Should have only unique results
        assert len(results) == 2
        assert "Same result" in results
        assert "Different result" in results

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_results_sorted_by_score(self, mock_format, generator, sample_slides):
        """Test that results are sorted by score in descending order."""
        mock_format.return_value = "Test content"
        generator.chat_model.invoke.return_value.content = "test query"

        # Mock results with different scores
        unsorted_results = [
            ("Low score result", 0.3),
            ("High score result", 0.9),
            ("Medium score result", 0.6),
        ]
        generator.vector_store.query.return_value = unsorted_results

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )

        # Results should be in order of decreasing score
        assert results[0] == "High score result"
        assert results[1] == "Medium score result"
        assert results[2] == "Low score result"

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_exception_handling_in_main_workflow(
        self, mock_format, generator, sample_slides
    ):
        """Test exception handling in main workflow."""
        mock_format.side_effect = Exception("Format failed")

        results = generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )
        assert results == []  # Should return empty list on exception


class TestRAGQueryGeneratorMultipleLanguages:
    """Tests for multi-language query generation."""

    @pytest.fixture
    def multilang_generator(self, mock_chat_model, mock_vectorstore):
        """Create a multi-language RAGQueryGenerator."""
        mock_vectorstore.get_available_languages.return_value = ["en", "de", "fr"]
        return RAGQueryGenerator(
            tag="test", chat_model=mock_chat_model, vector_store=mock_vectorstore
        )

    @patch("scriptify.core.llm.rag.query_generator.format_slides")
    def test_queries_generated_for_all_languages(
        self, mock_format, multilang_generator, sample_slides
    ):
        """Test that queries are generated for all available languages."""
        mock_format.return_value = "Test content"
        multilang_generator.chat_model.invoke.return_value.content = "test query"
        multilang_generator.vector_store.query.return_value = []

        multilang_generator.generate_rag_queries_and_retrieve(
            sample_slides, max_sources=5, score_threshold=0.3
        )

        # Should be called once for each language
        assert multilang_generator.chat_model.invoke.call_count == 3

        # Check that different language prompts were used
        calls = multilang_generator.chat_model.invoke.call_args_list
        call_contents = [call[0][0] for call in calls]

        # Should contain different language specifications
        assert any("en" in content for content in call_contents)
        assert any("de" in content for content in call_contents)
        assert any("fr" in content for content in call_contents)
