"""Block model for structured content representation."""

import uuid
from enum import Enum
from typing import Optional

import defusedxml.ElementTree as ET
from langchain_core.language_models.chat_models import BaseChatModel
from lxml import etree
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

from scriptify.core.llm.prompts import XML_REPAIR_PROMPT
from scriptify.utils.logging import get_logger

logger = get_logger(__name__)


class BlockType(Enum):
    """The type of block."""

    BLOCK = "block"
    UPDATE = "update"
    DELETE = "delete"
    ADD = "add"
    MOVE = "move"


class Block(BaseModel):
    """A block of text."""

    id: int = Field(ge=-1)
    after: Optional[int] = Field(default=None)
    text: str
    type: BlockType

    def to_xml(self) -> str:
        """Convert the block to XML string."""
        return f"<{self.type.value} id='{self.id}'>\n{self.text}\n</{self.type.value}>"


@retry(
    stop=stop_after_attempt(2),
    wait=wait_exponential(multiplier=0.5, min=0.5, max=2),
    reraise=True,
)
def _repair_xml_with_llm(
    broken_xml: str, error_message: str, chat_model: BaseChatModel
) -> str:
    """Attempt to repair broken XML using an LLM.

    :param broken_xml: The broken XML string
    :param error_message: The parsing error message
    :param chat_model: Chat model to use for repair
    :return: Repaired XML string
    :raises Exception: If repair fails
    """
    logger.info("Attempting XML repair with LLM: " + broken_xml[:100])
    repair_prompt = XML_REPAIR_PROMPT.format(
        broken_xml=broken_xml, error_message=error_message
    )
    try:
        # As we use langchains cache, we need to add a random string so the cache isnt triggered
        # TODO: cleanup this hack
        cache_invalidor = str(uuid.uuid4())[:4]
        response = chat_model.invoke(
            repair_prompt + f"\n\n<request_id>{cache_invalidor}</request_id>"
        )
        if hasattr(response, "content") and isinstance(response.content, str):
            repaired_xml = response.content.strip()
            logger.debug("LLM repair attempt: %s", repaired_xml[:200])
            return repaired_xml
        else:
            raise ValueError("Invalid response format from LLM")
    except Exception as e:
        logger.error("LLM XML repair failed: %s", e)
        raise


def load_block_from_xml(xml_string: str) -> Block:
    """Load a Block from XML string with validation.

    :param xml_string: XML string where tag name is block type, id is attribute, text is content
    :return: Block instance
    :raises ValueError: If XML is malformed or invalid
    """
    if not xml_string or not xml_string.strip():
        raise ValueError("XML string cannot be empty")

    try:
        parser = etree.XMLParser(recover=False)
        element = etree.fromstring(xml_string.encode("utf-8"), parser)
    except etree.XMLSyntaxError as e:
        raise ValueError(f"Invalid XML format: {e}") from e

    return _load_block_from_xml(element)


def _load_block_from_xml(xml_element: etree._Element) -> Block:  # type: ignore
    """Load a Block from an lxml Element with validation.

    :param xml_element: lxml Element where tag name is block type, id is attribute, text is content
    :return: Block instance
    :raises ValueError: If element is invalid
    """
    # Map tag name to BlockType with validation
    tag_name: str = str(xml_element.tag).lower()
    try:
        block_type = BlockType(tag_name)
    except ValueError as e:
        raise ValueError(f"Invalid block type '{tag_name}': {e}") from e

    # Extract id attribute with validation
    id_attr = xml_element.get("id")
    if id_attr is None:
        if block_type == BlockType.ADD:
            # ADD blocks can have no id, default to 0
            block_id = 0
        else:
            raise ValueError(
                f"Missing 'id' attribute for block type '{block_type.value}'"
            )
    else:
        try:
            block_id = int(id_attr)
            if block_id < 0:
                raise ValueError(f"Block ID must be non-negative, got {block_id}")
        except ValueError as e:
            raise ValueError(f"Invalid block ID '{id_attr}': {e}") from e

    # Extract after attribute with validation
    after_attr = xml_element.get("after")
    if after_attr is not None:
        if block_type == BlockType.MOVE or block_type == BlockType.ADD:
            block_after = int(after_attr)
        else:
            raise ValueError(
                f"Invalid block type '{block_type.value}' for 'after' attribute"
            )
    else:
        if block_type == BlockType.MOVE:
            raise ValueError(
                f"Missing 'after' attribute for block type '{block_type.value}'"
            )
        block_after = None

    # Extract text content
    text = xml_element.text or ""

    return Block(
        id=block_id, text=text.strip(" \n"), type=block_type, after=block_after
    )


def load_blocks_from_xml(
    xml_string: str, chat_model: Optional[BaseChatModel] = None
) -> list[Block]:
    """Load a list of Blocks from XML string with error handling and repair.

    :param xml_string: XML string where tag name is block type, id is attribute, text is content
    :param chat_model: Optional chat model for XML repair
    :return: List of Block instances
    :raises ValueError: If XML is malformed or no valid blocks found after retries
    """
    if not xml_string or not xml_string.strip():
        return []

    xml_string = xml_string.strip()

    try:
        # Wrap in root element if not already wrapped
        if not xml_string.startswith("<root>"):
            wrapped_in_root = f"<root>{xml_string}</root>"
        else:
            wrapped_in_root = xml_string

        try:
            parser = etree.XMLParser(recover=True)
            root = etree.fromstring(wrapped_in_root.encode("utf-8"), parser)
        except Exception as e:
            raise ValueError(f"Invalid XML format: {e}") from e

        blocks: list[Block] = []
        for block_element in root:
            try:
                block = _load_block_from_xml(block_element)
                blocks.append(block)
            except (ValueError, ET.ParseError) as e:
                # Log warning but continue processing other blocks
                logger.warning("Failed to parse block: %s", e)
                continue

        if not blocks:
            raise ValueError("No valid blocks found in XML")

        return blocks

    except ET.ParseError as e:
        if chat_model:
            try:
                repaired_xml = _repair_xml_with_llm(xml_string, str(e), chat_model)
                logger.info("Attempting XML repair with LLM")
                # Recursively call with repaired XML (but avoid infinite recursion by not retrying repair)
                return load_blocks_from_xml(repaired_xml, None)
            except Exception as repair_error:
                logger.error("XML repair failed: %s", repair_error)
                raise ValueError(f"XML parsing and repair failed: {e}") from e
        else:
            logger.warning("No chat model available for XML repair")
            raise ValueError(f"Invalid XML format: {e}") from e
