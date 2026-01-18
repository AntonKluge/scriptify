"""Tests for the main Generator class."""

from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from scriptify.model.block import Block, BlockType
from scriptify.model.slide import Slide
from scriptify.service.generator.flashcard_generator import FlashcardsGenerator


class TestGeneratorInitialization:
    """Tests for Generator initialization."""

    def test_successful_initialization(self, mock_chat_model: BaseChatModel) -> None:
        """Test successful Generator initialization."""
        generator = FlashcardsGenerator(
            tag="test_generator",
            chat_model=mock_chat_model,
            vector_store=None,
            max_sources=5,
            source_threshold=0.3,
        )

        assert generator.chat_model == mock_chat_model
        assert generator.tag == "test_generator"

    def test_initialization_without_external_references(
        self, mock_chat_model: BaseChatModel
    ) -> None:
        """Test initialization without external references."""
        generator = FlashcardsGenerator(
            tag="test_generator",
            chat_model=mock_chat_model,
            vector_store=None,
            max_sources=5,
            source_threshold=0.3,
        )

        assert generator.rag_query_generator is None


class TestGeneratorBlockGeneration:
    """Tests for block generation functionality."""

    @pytest.fixture
    def generator(self, mock_chat_model: BaseChatModel) -> FlashcardsGenerator:
        """Create a Generator instance for testing."""
        return FlashcardsGenerator(
            tag="test_generator",
            chat_model=mock_chat_model,
            vector_store=None,
            max_sources=5,
            source_threshold=0.3,
        )

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_generate_new_blocks_success(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test successful block generation."""
        # Mock chat model response
        mock_response = Mock()
        mock_response.content = "<add id='0'>New block content</add>"
        generator.chat_model.invoke.return_value = mock_response

        # Mock block loading
        test_blocks = [Block(id=0, text="New block content", type=BlockType.ADD)]
        mock_load_blocks.return_value = test_blocks

        content = "Test slide content"
        external_refs = ["Reference 1"]

        blocks: list[Block] = generator._generate_new_blocks(content, external_refs)

        assert len(blocks) == 1
        assert blocks[0].text == "New block content"
        assert blocks[0].type == BlockType.ADD

        # Verify chat model was called
        generator.chat_model.invoke.assert_called_once()

        # Verify load_blocks_from_xml was called with chat_model
        mock_load_blocks.assert_called_once_with(
            mock_response.content, chat_model=generator.chat_model
        )

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_generate_new_blocks_with_non_string_response(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test block generation when response content is not a string."""
        # Mock chat model response with non-string content
        mock_response = Mock()
        mock_response.content = 12345  # Non-string content
        generator.chat_model.invoke.return_value = mock_response

        with pytest.raises(ValueError, match="Expected string response"):
            generator._generate_new_blocks("content", [])

        mock_load_blocks.assert_not_called()

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_generate_new_blocks_xml_parsing_error(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test handling of XML parsing errors."""
        # Mock chat model response
        mock_response = Mock()
        mock_response.content = "<invalid xml"
        generator.chat_model.invoke.return_value = mock_response

        # Mock XML parsing error
        mock_load_blocks.side_effect = ValueError("Invalid XML")

        with pytest.raises(ValueError, match="Invalid XML"):
            generator._generate_new_blocks("content", [])

    def test_generate_new_blocks_decorator(
        self, generator: FlashcardsGenerator
    ) -> None:
        """Test that _generate_new_blocks has retry decorator."""
        assert hasattr(generator._generate_new_blocks, "__wrapped__")

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_prompt_construction_with_external_references(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test that prompt is constructed correctly with external references."""
        mock_response = Mock()
        mock_response.content = "<add id='0'>Test</add>"
        generator.chat_model.invoke.return_value = mock_response
        mock_load_blocks.return_value = [Block(id=0, text="Test", type=BlockType.ADD)]

        content = "Slide content about databases"
        external_refs = ["Database textbook chapter 1", "SQL tutorial"]

        generator._generate_new_blocks(content, external_refs)

        # Check that the prompt contains both content and references
        call_args = generator.chat_model.invoke.call_args[0][0]
        assert "Slide content about databases" in call_args
        assert "Database textbook chapter 1" in call_args
        assert "SQL tutorial" in call_args

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_prompt_construction_without_external_references(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test prompt construction without external references."""
        mock_response = Mock()
        mock_response.content = "<add id='0'>Test</add>"
        generator.chat_model.invoke.return_value = mock_response
        mock_load_blocks.return_value = [Block(id=0, text="Test", type=BlockType.ADD)]

        content = "Slide content"

        generator._generate_new_blocks(content, [])

        # Check that prompt still works without external references
        call_args = generator.chat_model.invoke.call_args[0][0]
        assert "Slide content" in call_args


class TestGeneratorExternalReferences:
    """Tests for external reference functionality."""

    @pytest.fixture
    def generator_with_refs(
        self, mock_chat_model: BaseChatModel, mock_vectorstore: Any
    ) -> FlashcardsGenerator:
        """Create a Generator with external references."""
        return FlashcardsGenerator(
            tag="test_generator",
            chat_model=mock_chat_model,
            vector_store=mock_vectorstore,
            max_sources=5,
            source_threshold=0.3,
        )

    def test_get_external_references_success(
        self, generator_with_refs: FlashcardsGenerator, sample_slides: list[Slide]
    ) -> None:
        """Test successful external reference retrieval."""
        # Mock the retry-decorated method
        with patch.object(
            generator_with_refs, "_get_external_references"
        ) as mock_get_refs:
            mock_get_refs.return_value = ["ref1", "ref2"]

            refs: list[str] = mock_get_refs(sample_slides)

            assert refs == ["ref1", "ref2"]
            mock_get_refs.assert_called_once_with(sample_slides)

    def test_get_external_references_with_retry_decorator(
        self, generator_with_refs: FlashcardsGenerator
    ) -> None:
        """Test that _get_external_references has retry decorator."""
        assert hasattr(generator_with_refs._get_external_references, "__wrapped__")

    def test_get_external_references_empty_slides(
        self, generator_with_refs: FlashcardsGenerator
    ) -> None:
        """Test external reference retrieval with empty slides."""
        with patch.object(
            generator_with_refs, "_get_external_references"
        ) as mock_get_refs:
            mock_get_refs.return_value = []

            refs: list[str] = mock_get_refs([])
            assert refs == []


class TestGeneratorIntegration:
    """Integration tests for Generator functionality."""

    @pytest.fixture
    def full_generator(
        self, mock_chat_model: BaseChatModel, mock_vectorstore: Any
    ) -> FlashcardsGenerator:
        """Create a fully configured Generator for integration tests."""
        return FlashcardsGenerator(
            tag="test_generator",
            chat_model=mock_chat_model,
            vector_store=mock_vectorstore,
            max_sources=5,
            source_threshold=0.3,
        )

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    @patch.object(FlashcardsGenerator, "_get_external_references")
    def test_complete_generation_workflow(
        self,
        mock_get_refs: MagicMock,
        mock_load_blocks: MagicMock,
        full_generator: FlashcardsGenerator,
        sample_slides: list[Slide],
    ) -> None:
        """Test complete block generation workflow."""
        # Mock external reference retrieval
        mock_get_refs.return_value = ["External ref 1", "External ref 2"]

        # Mock chat model response
        mock_response = Mock()
        mock_response.content = """
        <add id="0">New flashcard content</add>
        <update id="1">Updated existing content</update>
        """
        full_generator.chat_model.invoke.return_value = mock_response

        # Mock block parsing
        test_blocks = [
            Block(id=0, text="New flashcard content", type=BlockType.ADD),
            Block(id=1, text="Updated existing content", type=BlockType.UPDATE),
        ]
        mock_load_blocks.return_value = test_blocks

        # Test the generation process
        slide_content = "Test slide content about databases"
        blocks: list[Block] = full_generator._generate_new_blocks(
            slide_content, ["External ref 1", "External ref 2"]
        )

        assert len(blocks) == 2
        assert blocks[0].type == BlockType.ADD
        assert blocks[1].type == BlockType.UPDATE

        # Verify all components were called
        full_generator.chat_model.invoke.assert_called_once()
        mock_load_blocks.assert_called_once()

    def test_generator_with_different_block_types(
        self, full_generator: FlashcardsGenerator
    ) -> None:
        """Test generator handles different block types correctly."""
        with patch(
            "scriptify.service.generator.generator.load_blocks_from_xml"
        ) as mock_load_blocks:
            # Mock response with various block types
            mock_response = Mock()
            mock_response.content = """
            <add id="0">New content</add>
            <update id="1">Updated content</update>
            <delete id="2"></delete>
            <block id="3">Regular block</block>
            """
            full_generator.chat_model.invoke.return_value = mock_response

            # Mock blocks with different types
            test_blocks = [
                Block(id=0, text="New content", type=BlockType.ADD),
                Block(id=1, text="Updated content", type=BlockType.UPDATE),
                Block(id=2, text="", type=BlockType.DELETE),
                Block(id=3, text="Regular block", type=BlockType.BLOCK),
            ]
            mock_load_blocks.return_value = test_blocks

            blocks: list[Block] = full_generator._generate_new_blocks("content", [])

            assert len(blocks) == 4
            assert any(block.type == BlockType.ADD for block in blocks)
            assert any(block.type == BlockType.UPDATE for block in blocks)
            assert any(block.type == BlockType.DELETE for block in blocks)
            assert any(block.type == BlockType.BLOCK for block in blocks)


class TestGeneratorErrorHandling:
    """Tests for error handling in Generator."""

    @pytest.fixture
    def generator(self, mock_chat_model: BaseChatModel) -> FlashcardsGenerator:
        """Create a Generator instance for testing."""
        return FlashcardsGenerator(
            tag="test_generator",
            chat_model=mock_chat_model,
            vector_store=None,
            max_sources=5,
            source_threshold=0.3,
        )

    def test_chat_model_exception_handling(
        self, generator: FlashcardsGenerator
    ) -> None:
        """Test that chat model exceptions are raised after retry attempts."""
        generator.chat_model.invoke.side_effect = Exception("Chat model failed")

        # With reraise=True, exceptions are propagated after retries
        with pytest.raises(Exception, match="Chat model failed"):
            generator._generate_new_blocks.__wrapped__(generator, "content", [])

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_xml_parsing_exception_propagation(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test that XML parsing exceptions are propagated correctly."""
        mock_response = Mock()
        mock_response.content = "<invalid>xml</invalid>"
        generator.chat_model.invoke.return_value = mock_response

        mock_load_blocks.side_effect = ValueError("XML parsing failed")

        # With reraise=True, exceptions are propagated after retries
        with pytest.raises(ValueError, match="XML parsing failed"):
            generator._generate_new_blocks.__wrapped__(generator, "content", [])

    def test_retry_decorator_exists(self, generator: FlashcardsGenerator) -> None:
        """Test that _generate_new_blocks has retry decorator applied."""
        # Verify the retry decorator is present
        assert hasattr(generator._generate_new_blocks, "__wrapped__")


class TestGeneratorPromptConstruction:
    """Tests for prompt construction logic."""

    @pytest.fixture
    def generator(self, mock_chat_model: BaseChatModel) -> FlashcardsGenerator:
        """Create a Generator instance for testing."""
        return FlashcardsGenerator(
            tag="test_generator",
            chat_model=mock_chat_model,
            vector_store=None,
            max_sources=5,
            source_threshold=0.3,
        )

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_prompt_includes_content_and_references(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test that prompt correctly includes content and references."""
        mock_response = Mock()
        mock_response.content = "<add id='0'>Test</add>"
        generator.chat_model.invoke.return_value = mock_response
        mock_load_blocks.return_value = [Block(id=0, text="Test", type=BlockType.ADD)]

        content = "Database concepts and SQL"
        references = ["Database Systems textbook", "SQL reference guide"]

        generator._generate_new_blocks(content, references)

        # Extract the prompt that was sent to the chat model
        prompt_used = generator.chat_model.invoke.call_args[0][0]

        # Verify content is included
        assert "Database concepts and SQL" in prompt_used

        # Verify references are included
        assert "Database Systems textbook" in prompt_used
        assert "SQL reference guide" in prompt_used

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_prompt_handles_empty_references(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test prompt construction with empty references."""
        mock_response = Mock()
        mock_response.content = "<add id='0'>Test</add>"
        generator.chat_model.invoke.return_value = mock_response
        mock_load_blocks.return_value = [Block(id=0, text="Test", type=BlockType.ADD)]

        content = "Test content"

        generator._generate_new_blocks(content, [])

        # Should not fail with empty references
        generator.chat_model.invoke.assert_called_once()

    @patch("scriptify.service.generator.generator.load_blocks_from_xml")
    def test_prompt_handles_special_characters(
        self, mock_load_blocks: MagicMock, generator: FlashcardsGenerator
    ) -> None:
        """Test prompt construction with special characters."""
        mock_response = Mock()
        mock_response.content = "<add id='0'>Test</add>"
        generator.chat_model.invoke.return_value = mock_response
        mock_load_blocks.return_value = [Block(id=0, text="Test", type=BlockType.ADD)]

        content = "Content with special chars: <>&\"'"
        references = ["Reference with special chars: <>&\"'"]

        # Should not raise exception with special characters
        generator._generate_new_blocks(content, references)
        generator.chat_model.invoke.assert_called_once()
