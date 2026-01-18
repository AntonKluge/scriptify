"""Flashcard generator for creating study materials from lectures."""

from scriptify.model.block import Block
from scriptify.service.generator.generator import Generator
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class FlashcardsGenerator(Generator):
    """Generator for creating flashcards from lecture content."""

    def _describe_purpose(self) -> str:
        """Describe the purpose of flashcard generation.

        :return: Purpose description for LLM prompts
        """
        return "Generate flashcards for the lecture with a keyword or question as key and the answer as value."

    def _describe_format(self) -> str:
        """Describe the flashcard output format.

        :return: Format description for LLM prompts
        """
        return "The format should be 'keyword -> answer' for each flashcard, separated by two newlines. Inside the answer you can write longer text, use markdown, codeblocks, list etc, but not two newlines."

    def _merge_blocks(self, blocks: list[Block]) -> str:
        """Merge flashcard blocks into final output.

        :param blocks: List of flashcard blocks to merge
        :return: Merged flashcard content
        """
        logger.debug("Merging %d flashcard blocks", len(blocks))

        if not blocks:
            logger.warning("No blocks provided for flashcard merging")
            return ""

        # Filter out empty blocks and join with double newlines
        valid_blocks = [block.text.strip() for block in blocks if block.text.strip()]
        logger.debug(
            "Found %d valid flashcard blocks after filtering", len(valid_blocks)
        )

        result = "\n\n".join(valid_blocks)
        logger.debug("Merged flashcard content length: %d characters", len(result))
        return result
