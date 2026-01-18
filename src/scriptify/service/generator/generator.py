"""Base generator class for content generation from lectures."""

import logging
import time
import uuid
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import BaseMessage
from tenacity import retry, stop_after_attempt, wait_exponential

from scriptify.core.llm.prompts import PROMPT_GENERATE_NEW_BLOCKS
from scriptify.core.llm.rag.query_generator import RAGQueryGenerator
from scriptify.core.llm.rag.vector_store import VectorStore
from scriptify.model.block import Block, BlockType, load_blocks_from_xml
from scriptify.model.lecture import Lecture
from scriptify.service.slide_service import format_slides, pack_slides
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class Generator(ABC):
    """Base class for generating content from lectures."""

    def __init__(
        self,
        tag: str,
        chat_model: BaseChatModel,
        vector_store: Optional[VectorStore],
        max_sources: int,
        source_threshold: float,
    ) -> None:
        """Initialize the generator.

        :param tag: Identifier for the generator instance
        :param chat_model: Language model for content generation
        :param vector_store: Optional vector store for RAG queries
        :param max_sources: Maximum number of sources to retrieve from references
        """
        self._generator_id = str(uuid.uuid4())[:8]
        self.tag = tag
        self.chat_model = chat_model
        self.max_sources = max_sources
        self.source_threshold = source_threshold
        if vector_store:
            self.rag_query_generator = RAGQueryGenerator(
                tag=tag, chat_model=chat_model, vector_store=vector_store
            )
        else:
            self.rag_query_generator = None
        self.blocks: list[Block] = []

    @abstractmethod
    def _describe_purpose(self) -> str:
        """Describe the purpose of this generator.

        :return: Purpose description for prompts
        """
        pass

    @abstractmethod
    def _describe_format(self) -> str:
        """Describe the output format for this generator.

        :return: Format description for prompts
        """
        pass

    @abstractmethod
    def _merge_blocks(self, blocks: list[Block]) -> str:
        """Merge blocks into final output format.

        :param blocks: List of blocks to merge
        :return: Formatted output string
        """
        pass

    def generate(self, lecture: Lecture, output_file: Path) -> None:
        """Generate content from lecture and write to output file.

        :param lecture: Input lecture to process
        :param output_file: Path to write generated content
        :raises ValueError: If content generation fails
        :raises IOError: If file writing fails
        """
        start_time = time.time()
        logger.info("Starting content generation for lecture: %s", lecture.title)

        try:
            # Time slide packing
            pack_size = 6 if lecture.slides[0].commentary_summary is not None else 3
            grouped_slides = pack_slides(
                lecture, 1000 * pack_size
            )  # TODO: Make this configurable / fine tune
            logger.debug("Slide packing completed (%d groups)", len(grouped_slides))

            for i, slides in enumerate(grouped_slides):
                batch_start = time.time()
                logger.info(
                    f"Processing batch {i+1}/{len(grouped_slides)}: {len(slides)} slides. Current block count: {len(self.blocks)}"
                )

                content = format_slides(slides)

                # Get external references with retry logic
                ref_start = time.time()
                external_references = self._get_external_references(slides)
                ref_duration = time.time() - ref_start
                logger.debug(
                    "External references retrieved in %.2f seconds (%d refs)",
                    ref_duration,
                    len(external_references),
                )

                # Generate new blocks with retry logic
                gen_start = time.time()
                new_blocks = self._generate_new_blocks(content, external_references)
                gen_duration = time.time() - gen_start
                logger.debug(
                    "Block generation completed in %.2f seconds (%d blocks)",
                    gen_duration,
                    len(new_blocks),
                )

                self._merge_new_blocks(new_blocks)

                batch_duration = time.time() - batch_start
                logger.info(
                    "Batch %d/%d completed in %.2f seconds",
                    i + 1,
                    len(grouped_slides),
                    batch_duration,
                )

            # Time final merge and output
            output_str = self._merge_blocks(self.blocks)
            logger.debug("Block merging completed (%d chars)", len(output_str))

            # Time file writing
            output_file.parent.mkdir(parents=True, exist_ok=True)
            output_file.write_text(output_str, encoding="utf-8")
            logger.debug("File writing completed")

            total_duration = time.time() - start_time
            logger.info(
                "Content generation completed successfully in %.2f seconds. Output: %s",
                total_duration,
                output_file,
            )

        except Exception as e:
            error_duration = time.time() - start_time
            logger.error(
                "Content generation failed after %.2f seconds: %s", error_duration, e
            )
            # raise ValueError(f"Content generation failed: {e}") from e
        finally:
            self.blocks = []

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=5, max=25),
        reraise=True,
    )
    def _get_external_references(self, slides: list[Any]) -> list[str]:
        """Get external references with retry logic using tenacity.

        :param slides: List of slides to process
        :return: List of external references
        :raises ValueError: If all retries fail
        """
        logger.debug("Attempting to retrieve external references")

        try:
            if self.rag_query_generator is not None:
                refs = self.rag_query_generator.generate_rag_queries_and_retrieve(
                    slides,
                    max_sources=self.max_sources,
                    score_threshold=self.source_threshold,
                )
                logger.debug("Successfully retrieved %d external references", len(refs))
                return refs
            else:
                logger.debug(
                    "No RAG query generator available, returning empty references"
                )
                return []
        except Exception as e:
            logger.warning("External reference attempt failed: %s", e)
            raise ValueError(f"Failed to get external references: {e}") from e

    @retry(
        stop=stop_after_attempt(4),
        wait=wait_exponential(multiplier=1, min=60, max=300),
        reraise=True,
    )
    def _get_raw_new_blocks(
        self, content: str, external_references: list[str]
    ) -> tuple[str, BaseMessage]:
        """Get raw new blocks from content and references."""
        prompt_start = time.time()
        prompt = PROMPT_GENERATE_NEW_BLOCKS.format(
            purpose=self._describe_purpose(),
            output_format=self._describe_format(),
            slides=content,
            current_script="\n".join([block.to_xml() for block in self.blocks]),
            external_references="\n".join(external_references),
        )
        prompt_duration = time.time() - prompt_start
        logger.debug("Prompt construction completed in %.3f seconds", prompt_duration)

        logger.info(f"Prompting LLM with {len(prompt)} characters.")
        logger.debug("LLM prompt preview: %s...", prompt[:200].replace("\n", " "))

        llm_start = time.time()
        response = self.chat_model.invoke(prompt)
        llm_duration = time.time() - llm_start
        logger.debug("LLM response received in %.2f seconds", llm_duration)

        return prompt, response

    def _insert_after(self, block: Block, after: int) -> None:
        """Insert a block after a given block id"""
        for i, b in enumerate(self.blocks):
            if b.id >= after:
                self.blocks.insert(i + 1, block)
                return

        logger.warning(f"Block ID {after} not found, adding to end of list")
        self.blocks.append(block)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=5, max=25),
        reraise=True,
    )
    def _generate_new_blocks(
        self, content: str, external_references: list[str]
    ) -> list[Block]:
        """Generate new blocks from content and references.

        :param content: Content to process
        :param external_references: External reference materials
        :return: List of generated blocks
        :raises ValueError: If response is not a string
        """
        prompt, response = self._get_raw_new_blocks(content, external_references)

        if logger.isEnabledFor(logging.DEBUG):
            folder_path = Path(
                f"./data/debug/{self.tag}/{self._generator_id}/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            )
            folder_path.mkdir(parents=True, exist_ok=True)
            with open(folder_path / "prompt.txt", "w") as f:
                f.write(prompt)
            with open(folder_path / "response.txt", "w") as f:
                if isinstance(response.content, str):
                    f.write(response.content)

        if isinstance(response.content, str):
            parse_start = time.time()
            blocks = load_blocks_from_xml(response.content, chat_model=self.chat_model)
            parse_duration = time.time() - parse_start
            logger.debug(
                "XML parsing completed in %.3f seconds (%d blocks)",
                parse_duration,
                len(blocks),
            )
            logger.debug(
                "LLM response preview: %s...",
                str(response.content)[:200].replace("\n", " "),
            )
            return blocks
        else:
            logger.error("Unexpected response type from LLM: %s", type(response.content))  # type: ignore
            raise ValueError(f"Expected string response, got {type(response.content)}")  # type: ignore

    def _merge_new_blocks(self, new_blocks: list[Block]) -> None:
        """Merge new blocks into existing blocks list.

        :param new_blocks: List of new blocks to merge
        :raises ValueError: If block type is invalid
        :raises IndexError: If block ID is out of range
        """
        logger.debug(
            "Merging %d new blocks into existing %d blocks",
            len(new_blocks),
            len(self.blocks),
        )

        # Create a dictionary for quick access to blocks by their ID
        blocks_by_id = {block.id: block for block in self.blocks}
        logger.debug(
            "Created block lookup dictionary with %d entries", len(blocks_by_id)
        )

        add_count = update_count = delete_count = move_count = error_count = 0

        for block in new_blocks:
            try:
                if block.type == BlockType.ADD:
                    text_preview = block.text[:100].replace("\n", " - ")
                    logger.info(f"Adding 'ADD' block with text '{text_preview}'")
                    logger.debug("Added block has %d characters", len(block.text))
                    # This will be re-indexed later, so the ID is temporary
                    new_block = Block(id=-1, text=block.text, type=BlockType.BLOCK)
                    if block.after is None:
                        self.blocks.append(new_block)
                    else:
                        self._insert_after(new_block, block.after)
                    add_count += 1
                elif block.type == BlockType.UPDATE:
                    if block.id in blocks_by_id:
                        text_preview = block.text[:100].replace("\n", " ")
                        logger.info(
                            f"Updating block with ID: {block.id} with text '{text_preview}'"
                        )
                        logger.debug(
                            "Updated block %d: %d -> %d characters",
                            block.id,
                            len(blocks_by_id[block.id].text),
                            len(block.text),
                        )
                        blocks_by_id[block.id].text = block.text
                        update_count += 1
                    else:
                        logger.error(f"Block ID {block.id} for UPDATE not found")
                        error_count += 1
                elif block.type == BlockType.DELETE:
                    if block.id in blocks_by_id:
                        logger.info(f"Marking block with ID: {block.id} for deletion")
                        blocks_by_id[block.id].type = BlockType.DELETE
                        delete_count += 1
                    else:
                        logger.error(f"Block ID {block.id} for DELETE not found")
                        error_count += 1
                elif block.type == BlockType.MOVE:
                    if block.after is None:
                        logger.error(f"Block ID {block.id} for MOVE has no after ID")
                        error_count += 1
                        continue

                    if block.id in blocks_by_id:
                        logger.info(
                            f"Moving block with ID: {block.id} to position {block.after}"
                        )
                        new_block = Block(
                            id=-1,
                            text=blocks_by_id[block.id].text,
                            type=BlockType.BLOCK,
                        )
                        self._insert_after(new_block, block.after)
                        blocks_by_id[block.id].type = BlockType.DELETE
                        move_count += 1
                    else:
                        logger.error(f"Block ID {block.id} for MOVE not found")
                        error_count += 1
                else:
                    logger.error(f"Invalid block type: {block.type}")
                    error_count += 1
            except (ValueError, IndexError) as e:
                # Log error but continue processing other blocks
                logger.warning("Failed to process block %s: %s", block.id, e)
                error_count += 1
                continue

        # Filter out deleted blocks
        before_count = len(self.blocks)
        self.blocks = [b for b in self.blocks if b.type != BlockType.DELETE]
        after_count = len(self.blocks)
        logger.debug("Filtered out %d deleted blocks", before_count - after_count)

        # Re-index all blocks to ensure IDs are sequential and unique
        for i, b in enumerate(self.blocks):
            b.id = i
            b.type = BlockType.BLOCK

        logger.info(
            "Block merging complete: %d added, %d updated, %d moved,%d deleted, %d errors. Total blocks: %d",
            add_count,
            update_count,
            move_count,
            delete_count,
            error_count,
            len(self.blocks),
        )
