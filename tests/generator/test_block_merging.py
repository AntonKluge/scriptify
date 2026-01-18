"""Tests for block merging functionality in Generator class."""

from unittest.mock import patch

import pytest
from langchain_core.language_models.chat_models import BaseChatModel

from scriptify.model.block import Block, BlockType
from scriptify.service.generator.flashcard_generator import FlashcardsGenerator


class TestBlockMerging:
    """Tests for the _merge_new_blocks method."""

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

    @pytest.fixture
    def sample_existing_blocks(self) -> list[Block]:
        """Create sample existing blocks for testing."""
        return [
            Block(id=0, text="First block content", type=BlockType.BLOCK),
            Block(id=1, text="Second block content", type=BlockType.BLOCK),
            Block(id=2, text="Third block content", type=BlockType.BLOCK),
            Block(id=3, text="Fourth block content", type=BlockType.BLOCK),
        ]

    def test_add_block_without_after(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test adding a block without 'after' attribute (should append to end)."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=0, text="New content to add", type=BlockType.ADD)]

        generator._merge_new_blocks(new_blocks)

        # Should have one more block
        assert len(generator.blocks) == 5

        # Last block should contain the new content
        assert generator.blocks[4].text == "New content to add"
        assert generator.blocks[4].type == BlockType.BLOCK

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i

    def test_add_block_with_after(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test adding a block with 'after' attribute (should insert after specified block)."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [
            Block(id=0, text="Insert after block 1", type=BlockType.ADD, after=1)
        ]

        generator._merge_new_blocks(new_blocks)

        # Should have one more block
        assert len(generator.blocks) == 5

        # New block should be at position 2 (after block 1)
        assert generator.blocks[2].text == "Insert after block 1"
        assert generator.blocks[2].type == BlockType.BLOCK

        # Original blocks should still be there, just shifted
        assert generator.blocks[0].text == "First block content"
        assert generator.blocks[1].text == "Second block content"
        assert (
            generator.blocks[3].text == "Third block content"
        )  # shifted from position 2
        assert (
            generator.blocks[4].text == "Fourth block content"
        )  # shifted from position 3

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i

    def test_add_block_with_invalid_after(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test adding a block with invalid 'after' attribute.

        When an ADD block has an invalid 'after' ID, the block is added
        to the end of the list with a warning logged.
        """
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=0, text="Invalid after", type=BlockType.ADD, after=999)]

        # Should handle gracefully by adding to end
        generator._merge_new_blocks(new_blocks)

        # Block should be added to the end with next available ID
        assert len(generator.blocks) == 5
        assert generator.blocks[-1].text == "Invalid after"

    def test_update_existing_block(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test updating an existing block."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [
            Block(id=1, text="Updated second block content", type=BlockType.UPDATE)
        ]

        generator._merge_new_blocks(new_blocks)

        # Should still have same number of blocks
        assert len(generator.blocks) == 4

        # Block 1 should be updated
        assert generator.blocks[1].text == "Updated second block content"
        assert generator.blocks[1].type == BlockType.BLOCK

        # Other blocks should remain unchanged
        assert generator.blocks[0].text == "First block content"
        assert generator.blocks[2].text == "Third block content"
        assert generator.blocks[3].text == "Fourth block content"

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i

    def test_update_nonexistent_block(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test updating a nonexistent block."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=999, text="Update nonexistent", type=BlockType.UPDATE)]

        # Should handle the error gracefully
        generator._merge_new_blocks(new_blocks)

        # Should still have original blocks unchanged
        assert len(generator.blocks) == 4
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.text == sample_existing_blocks[i].text

    def test_delete_existing_block(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test deleting an existing block."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=1, text="", type=BlockType.DELETE)]

        generator._merge_new_blocks(new_blocks)

        # Should have one less block
        assert len(generator.blocks) == 3

        # Block 1 should be gone, others shifted
        assert generator.blocks[0].text == "First block content"
        assert generator.blocks[1].text == "Third block content"  # was block 2
        assert generator.blocks[2].text == "Fourth block content"  # was block 3

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i

    def test_delete_nonexistent_block(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test deleting a nonexistent block."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=999, text="", type=BlockType.DELETE)]

        # Should handle the error gracefully
        generator._merge_new_blocks(new_blocks)

        # Should still have original blocks unchanged
        assert len(generator.blocks) == 4
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.text == sample_existing_blocks[i].text

    def test_move_existing_block(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test moving an existing block to a new position."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=0, text="", type=BlockType.MOVE, after=2)]

        generator._merge_new_blocks(new_blocks)

        # Should still have same number of blocks
        assert len(generator.blocks) == 4

        # Block 0 should now be after block 2 (at position 3)
        assert generator.blocks[0].text == "Second block content"  # was block 1
        assert generator.blocks[1].text == "Third block content"  # was block 2
        assert (
            generator.blocks[2].text == "First block content"
        )  # moved from position 0
        assert generator.blocks[3].text == "Fourth block content"  # was block 3

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i

    def test_move_block_without_after(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test moving a block without 'after' attribute (should be an error)."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=0, text="", type=BlockType.MOVE)]

        # Should handle the error gracefully
        generator._merge_new_blocks(new_blocks)

        # Should still have original blocks unchanged
        assert len(generator.blocks) == 4
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.text == sample_existing_blocks[i].text

    def test_move_nonexistent_block(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test moving a nonexistent block."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [Block(id=999, text="", type=BlockType.MOVE, after=1)]

        # Should handle the error gracefully
        generator._merge_new_blocks(new_blocks)

        # Should still have original blocks unchanged
        assert len(generator.blocks) == 4
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.text == sample_existing_blocks[i].text

    def test_move_block_with_invalid_after(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test moving a block to an invalid position.

        When a MOVE block has an invalid 'after' ID, the block is moved
        to the end of the list with a warning logged.
        """
        generator.blocks = sample_existing_blocks.copy()
        original_first_text = sample_existing_blocks[0].text

        new_blocks = [Block(id=0, text="", type=BlockType.MOVE, after=999)]

        # Should handle gracefully by moving to end
        generator._merge_new_blocks(new_blocks)

        # Should still have same number of blocks, but block 0 moved to end
        assert len(generator.blocks) == 4
        assert generator.blocks[-1].text == original_first_text

    def test_multiple_operations_combined(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test multiple operations combined in one merge."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [
            Block(id=0, text="New content at end", type=BlockType.ADD),
            Block(id=1, text="Updated second block", type=BlockType.UPDATE),
            Block(id=3, text="", type=BlockType.DELETE),
            Block(id=2, text="", type=BlockType.MOVE, after=0),
        ]

        generator._merge_new_blocks(new_blocks)

        # Should have same number of blocks (1 added, 1 deleted)
        assert len(generator.blocks) == 4

        # Check expected final state:
        # - Block 0: "First block content" (original)
        # - Block 1: "Third block content" (moved from position 2)
        # - Block 2: "Updated second block" (updated block 1)
        # - Block 3: "New content at end" (added)
        assert generator.blocks[0].text == "First block content"
        assert generator.blocks[1].text == "Third block content"
        assert generator.blocks[2].text == "Updated second block"
        assert generator.blocks[3].text == "New content at end"

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.type == BlockType.BLOCK

    def test_empty_blocks_list(self, generator: FlashcardsGenerator) -> None:
        """Test merging with empty existing blocks list."""
        generator.blocks = []

        new_blocks = [
            Block(id=0, text="First block", type=BlockType.ADD),
            Block(id=1, text="Second block", type=BlockType.ADD),
        ]

        generator._merge_new_blocks(new_blocks)

        assert len(generator.blocks) == 2
        assert generator.blocks[0].text == "First block"
        assert generator.blocks[1].text == "Second block"

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.type == BlockType.BLOCK

    def test_empty_new_blocks_list(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test merging with empty new blocks list."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks: list[Block] = []

        generator._merge_new_blocks(new_blocks)

        # Should still have original blocks, but re-indexed
        assert len(generator.blocks) == 4
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.text == sample_existing_blocks[i].text
            assert block.type == BlockType.BLOCK

    def test_blocks_are_reindexed_after_merge(
        self, generator: FlashcardsGenerator
    ) -> None:
        """Test that all blocks are properly re-indexed after merge operations."""
        # Start with blocks that have non-sequential IDs
        generator.blocks = [
            Block(id=5, text="Block A", type=BlockType.BLOCK),
            Block(id=10, text="Block B", type=BlockType.BLOCK),
            Block(id=15, text="Block C", type=BlockType.BLOCK),
        ]

        new_blocks = [
            Block(id=0, text="New block", type=BlockType.ADD),
            Block(id=10, text="", type=BlockType.DELETE),  # Delete Block B
        ]

        generator._merge_new_blocks(new_blocks)

        # Should have 3 blocks (added 1, deleted 1)
        assert len(generator.blocks) == 3

        # All blocks should have sequential IDs starting from 0
        expected_ids = [0, 1, 2]
        actual_ids = [block.id for block in generator.blocks]
        assert actual_ids == expected_ids

        # All blocks should be of type BLOCK
        for block in generator.blocks:
            assert block.type == BlockType.BLOCK

    @patch("scriptify.service.generator.generator.logger")
    def test_logging_during_merge(
        self,
        mock_logger,
        generator: FlashcardsGenerator,
        sample_existing_blocks: list[Block],
    ) -> None:
        """Test that appropriate logging occurs during merge operations."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [
            Block(id=0, text="New content", type=BlockType.ADD),
            Block(id=1, text="Updated content", type=BlockType.UPDATE),
            Block(id=2, text="", type=BlockType.DELETE),
        ]

        generator._merge_new_blocks(new_blocks)

        # Verify that debug and info logs were called
        mock_logger.debug.assert_called()
        mock_logger.info.assert_called()

        # Check for specific log messages
        log_calls = [call.args[0] for call in mock_logger.info.call_args_list]
        assert any("Adding 'ADD' block" in msg for msg in log_calls)
        assert any("Updating block with ID: 1" in msg for msg in log_calls)
        assert any("Marking block with ID: 2 for deletion" in msg for msg in log_calls)

    def test_error_handling_continues_processing(
        self, generator: FlashcardsGenerator, sample_existing_blocks: list[Block]
    ) -> None:
        """Test that errors in processing one block don't stop processing of others."""
        generator.blocks = sample_existing_blocks.copy()

        new_blocks = [
            Block(
                id=999, text="Invalid update", type=BlockType.UPDATE
            ),  # Error: nonexistent ID
            Block(id=0, text="Valid addition", type=BlockType.ADD),  # Should still work
            Block(id=888, text="", type=BlockType.DELETE),  # Error: nonexistent ID
            Block(
                id=1, text="Valid update", type=BlockType.UPDATE
            ),  # Should still work
        ]

        generator._merge_new_blocks(new_blocks)

        # Should have processed the valid operations
        assert len(generator.blocks) == 5  # 4 original + 1 added

        # Check that valid operations were applied
        assert generator.blocks[4].text == "Valid addition"  # ADD worked
        assert generator.blocks[1].text == "Valid update"  # UPDATE worked

        # All blocks should be re-indexed
        for i, block in enumerate(generator.blocks):
            assert block.id == i
            assert block.type == BlockType.BLOCK
