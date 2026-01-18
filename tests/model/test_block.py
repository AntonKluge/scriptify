"""Tests for the Block model and XML parsing functionality."""

from unittest.mock import Mock

import pytest

from scriptify.model.block import (
    Block,
    BlockType,
    _repair_xml_with_llm,
    load_block_from_xml,
    load_blocks_from_xml,
)


class TestBlockType:
    """Tests for BlockType enum."""

    def test_block_type_values(self):
        """Test that all block types have correct values."""
        assert BlockType.BLOCK.value == "block"
        assert BlockType.UPDATE.value == "update"
        assert BlockType.DELETE.value == "delete"
        assert BlockType.ADD.value == "add"


class TestBlock:
    """Tests for Block model."""

    def test_block_creation(self):
        """Test basic block creation."""
        block = Block(id=1, text="Test content", type=BlockType.BLOCK)
        assert block.id == 1
        assert block.text == "Test content"
        assert block.type == BlockType.BLOCK

    def test_block_validation_negative_id(self):
        """Test that negative IDs are rejected."""
        with pytest.raises(ValueError):
            Block(id=-2, text="Test", type=BlockType.BLOCK)

    def test_block_to_xml(self):
        """Test XML serialization."""
        block = Block(id=1, text="Test content", type=BlockType.UPDATE)
        xml = block.to_xml()
        expected = "<update id='1'>\nTest content\n</update>"
        assert xml == expected

    def test_block_to_xml_with_special_characters(self):
        """Test XML serialization with special characters."""
        block = Block(id=0, text="Content with & < > characters", type=BlockType.ADD)
        xml = block.to_xml()
        assert "Content with & < > characters" in xml


class TestLoadBlockFromXML:
    """Tests for load_block_from_xml function."""

    def test_load_valid_block(self):
        """Test loading a valid block from XML."""
        xml = "<block id='1'>Test content</block>"
        block = load_block_from_xml(xml)
        assert block.id == 1
        assert block.text == "Test content"
        assert block.type == BlockType.BLOCK

    def test_load_add_block_without_id(self):
        """Test loading ADD block without ID (should default to 0)."""
        xml = "<add>New content</add>"
        block = load_block_from_xml(xml)
        assert block.id == 0
        assert block.text == "New content"
        assert block.type == BlockType.ADD

    def test_load_update_block(self):
        """Test loading UPDATE block."""
        xml = "<update id='5'>Updated content</update>"
        block = load_block_from_xml(xml)
        assert block.id == 5
        assert block.text == "Updated content"
        assert block.type == BlockType.UPDATE

    def test_load_delete_block(self):
        """Test loading DELETE block."""
        xml = "<delete id='3'></delete>"
        block = load_block_from_xml(xml)
        assert block.id == 3
        assert block.text == ""
        assert block.type == BlockType.DELETE

    def test_empty_xml_raises_error(self):
        """Test that empty XML raises ValueError."""
        with pytest.raises(ValueError, match="XML string cannot be empty"):
            load_block_from_xml("")

    def test_invalid_xml_raises_error(self):
        """Test that malformed XML raises ValueError."""
        with pytest.raises(ValueError, match="Invalid XML format"):
            load_block_from_xml("<unclosed tag")

    def test_invalid_block_type_raises_error(self):
        """Test that invalid block type raises ValueError."""
        with pytest.raises(ValueError, match="Invalid block type"):
            load_block_from_xml("<invalid id='1'>Content</invalid>")

    def test_missing_id_for_non_add_block_raises_error(self):
        """Test that missing ID for non-ADD blocks raises ValueError."""
        with pytest.raises(ValueError, match="Missing 'id' attribute"):
            load_block_from_xml("<update>Content</update>")

    def test_invalid_id_raises_error(self):
        """Test that invalid ID raises ValueError."""
        with pytest.raises(ValueError, match="Invalid block ID"):
            load_block_from_xml("<block id='not_a_number'>Content</block>")

    def test_negative_id_raises_error(self):
        """Test that negative ID raises ValueError."""
        with pytest.raises(ValueError, match="Block ID must be non-negative"):
            load_block_from_xml("<block id='-1'>Content</block>")


class TestLoadBlocksFromXML:
    """Tests for load_blocks_from_xml function with retry logic."""

    def test_load_multiple_valid_blocks(self, valid_xml_blocks):
        """Test loading multiple valid blocks."""
        blocks = load_blocks_from_xml(valid_xml_blocks)
        assert len(blocks) == 3

        assert blocks[0].type == BlockType.ADD
        assert blocks[0].id == 0
        assert blocks[0].text == "New content block"

        assert blocks[1].type == BlockType.UPDATE
        assert blocks[1].id == 1
        assert blocks[1].text == "Updated content"

        assert blocks[2].type == BlockType.DELETE
        assert blocks[2].id == 2
        assert blocks[2].text == ""

    def test_load_blocks_with_root_wrapper(self):
        """Test loading blocks already wrapped in root element."""
        xml = "<root><block id='1'>Content</block></root>"
        blocks = load_blocks_from_xml(xml)
        assert len(blocks) == 1
        assert blocks[0].text == "Content"

    def test_empty_xml_returns_empty_list(self):
        """Test that empty XML returns empty list."""
        assert load_blocks_from_xml("") == []
        assert load_blocks_from_xml("   ") == []

    def test_mixed_valid_invalid_blocks(self):
        """Test loading with mix of valid and invalid blocks."""
        xml = """
        <block id='1'>Valid block</block>
        <invalid id='2'>Invalid block type</invalid>
        <update id='3'>Another valid block</update>
        """
        blocks = load_blocks_from_xml(xml)
        assert len(blocks) == 2  # Only valid blocks loaded
        assert blocks[0].text == "Valid block"
        assert blocks[1].text == "Another valid block"

    def test_no_valid_blocks_raises_error(self):
        """Test that XML with no valid blocks raises ValueError."""
        xml = "<invalid>No valid blocks</invalid>"
        with pytest.raises(ValueError, match="No valid blocks found in XML"):
            load_blocks_from_xml(xml)

    def test_invalid_xml_with_recover_mode(self):
        """Test that lxml's recover mode handles malformed XML gracefully.

        Note: lxml's XMLParser with recover=True parses most malformed XML,
        so truly invalid blocks are filtered out rather than triggering repair.
        """
        # This XML has unclosed tags, but lxml will recover and parse it
        # The resulting elements won't be valid block types, so they're skipped
        invalid_xml = "<unclosed block"
        with pytest.raises(ValueError, match="No valid blocks found"):
            load_blocks_from_xml(invalid_xml)

    def test_semantically_invalid_blocks_filtered(self, invalid_xml_blocks):
        """Test that semantically invalid blocks are filtered out.

        lxml's recover mode parses malformed XML, but invalid block types
        are logged and skipped.
        """
        # The fixture has unclosed tags that lxml recovers from
        # lxml parses the first <add> tag successfully
        blocks = load_blocks_from_xml(invalid_xml_blocks)
        assert len(blocks) >= 1
        assert blocks[0].type == BlockType.ADD
        assert blocks[0].text == "Unclosed tag"

    def test_repair_xml_with_llm_exists(self):
        """Test that the _repair_xml_with_llm function has retry decorator."""
        # The retry decorator is on _repair_xml_with_llm, not load_blocks_from_xml
        assert hasattr(_repair_xml_with_llm, "__wrapped__")


class TestRepairXMLWithLLM:
    """Tests for _repair_xml_with_llm function."""

    def test_successful_repair(self):
        """Test successful XML repair."""
        mock_chat_model = Mock()
        mock_response = Mock()
        mock_response.content = "<block id='1'>Repaired content</block>"
        mock_chat_model.invoke.return_value = mock_response

        broken_xml = "<unclosed block"
        error_msg = "Unclosed tag error"

        repaired = _repair_xml_with_llm(broken_xml, error_msg, mock_chat_model)

        assert repaired == "<block id='1'>Repaired content</block>"
        mock_chat_model.invoke.assert_called_once()

    def test_repair_with_invalid_response_format(self):
        """Test repair with invalid response format."""
        mock_chat_model = Mock()
        mock_response = Mock()
        mock_response.content = None  # Invalid format
        mock_chat_model.invoke.return_value = mock_response

        with pytest.raises(ValueError, match="Invalid response format from LLM"):
            _repair_xml_with_llm("<broken>", "error", mock_chat_model)

    def test_repair_with_chat_model_exception(self):
        """Test repair when chat model raises exception."""
        mock_chat_model = Mock()
        mock_chat_model.invoke.side_effect = Exception("Chat model error")

        with pytest.raises(Exception):
            _repair_xml_with_llm("<broken>", "error", mock_chat_model)
